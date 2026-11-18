"""Clean-room oracle for the mu estimator, written from 07-mu-estimator.md (plus 01 §6, 03 §1b/§5,
04 §6 C1/C2) only. It never imports or reads jepa_mu.mu.*; it calls only the public APIs of
jepa_mu.data.tokenizers, jepa_mu.data.masks and jepa_mu.models.recipes.

Every place where 07 leaves a choice open is marked  # AMBIG-<n>  and listed in the report.

Run:  uv run --frozen python -I <this file>   (from the repo root)
Writes oracle_out.json next to this file: unrounded float64 values (repr), NaN -> null.
"""

import os

# 01 §6.6 item 2: single-threaded numerics, set before numpy loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import yaml  # noqa: E402

from jepa_mu.data.masks import MASK_SPECS, keep_moments, mu_draws  # noqa: E402
from jepa_mu.data.tokenizers import coord_token_index, flatten, spec_for, tokenize  # noqa: E402
from jepa_mu.models.recipes import load_recipe  # noqa: E402

REPO = Path("/home/mamut/all/programming/JEPA-RESEARCH")
FIX = REPO / "tests/fixtures/mu_fixture"
OUT = Path(__file__).resolve().parent / "oracle_out.json"

THRESH = 1.0  # 07 D1
EPS = 1e-6  # 07 D1 threshold audit
EXCL = 1e-12  # 07 D7, relative
SAT = 0.99  # 07 D9
UPSTREAM_FLOOR = 1e-12  # 07 D1 sorted recipe step 5, absolute


# --------------------------------------------------------------------------- config


def load_config():
    pipe = yaml.safe_load((REPO / "configs/mu/pipeline.yaml").read_text())["pipeline"]
    fx = yaml.safe_load((FIX / "pool.yaml").read_text())["fixture"]
    th = pipe["thresholds"]
    assert th["unstable"] == THRESH and th["eps"] == EPS
    assert th["exclude_rel"] == EXCL and th["saturation"] == SAT
    n_init = fx["overrides"]["n_init_draws"]  # fixture override (pool.yaml)
    return pipe, fx, n_init


# --------------------------------------------------------------------------- data side (D2-D4, D7)


def load_subsample(data_slug, tok_slug):
    man = json.loads((FIX / "manifests" / f"{data_slug}.json").read_text())
    d = FIX / "processed" / data_slug / man["prep_version"]
    z = np.load(d / "train.npz", allow_pickle=False)
    sub = json.loads((d / "mu_subsample.json").read_text())
    idx = np.asarray(sub["indices"], dtype=np.int64)  # rows in mu_subsample.json order (07 §7.1)
    spec = spec_for(tok_slug, man)
    if spec.kind == "tab":
        xin = (z["x"][idx], z["cat"][idx])
    else:
        xin = z["x"][idx]
    x = flatten(tokenize(spec, xin))
    n_train = int(man["split_counts"]["train"])  # AMBIG-C1: manifest split count = 03 §4 n_train
    return x, spec, n_train


def mask_side(mask_slug, seed, n_draws):
    spec = MASK_SPECS[mask_slug]
    draws = mu_draws(spec, np.random.default_rng(seed), n_draws)  # fresh generator per row (D3)
    rho, P = keep_moments(draws.context)
    # 07 D5: "the mean, over the same 1,024 D3 mask draws, of |target set| / T".
    # AMBIG-PTGT: masks.py's docstring pins float(draws.target.mean()); used here.
    p_tgt = float(draws.target.mean())
    return rho, P, p_tgt


def expand(rho, P, cti):
    """Token moments -> coordinate moments by repeating each token's bit (D3)."""
    return rho[cti], P[np.ix_(cti, cti)]


def data_side(x, m_mean, m_outer):
    """07 §7.1 data_side_from_x, steps 1-9."""
    assert x.dtype == np.float64 and x.ndim == 2 and x.flags.c_contiguous and np.isfinite(x).all()
    n, N = x.shape
    assert m_mean.shape == (N,) and m_outer.shape == (N, N)
    # step 2: Σ = xᵀx / n, symmetrized.  # AMBIG-MATMUL: (x.T @ x) / n, divide after the product
    S = x.T @ x / n
    S = (S + S.T) / 2
    lam = sla.eigh(S, eigvals_only=True)[::-1]
    # step 3: masked moments (D3)
    S11 = S * m_outer
    SX1 = S * m_mean[None, :]  # Σ · diag(ρ): column j scaled by ρ_j
    # step 4
    a_raw, V = sla.eigh((S11 + S11.T) / 2)
    a_raw = a_raw[::-1]
    V = V[:, ::-1]
    # step 5 (D7)
    n_valid = int(np.count_nonzero(a_raw > EXCL * a_raw[0]))
    a = a_raw[:n_valid]
    Vv = V[:, :n_valid]
    # step 6.  # AMBIG-M: M = (V_vᵀ Σ_X1) V_v, left to right
    M = Vv.T @ SX1 @ Vv
    c = np.diag(M).copy()
    r = np.abs(c) / a
    dec = float(np.linalg.norm(M - np.diag(np.diag(M))) / np.linalg.norm(M))
    # step 7
    a_all = np.maximum(a_raw, 0.0)
    assert np.array_equal(a, a_all[:n_valid])
    # step 8
    B = SX1.T @ SX1
    gamma = np.sqrt(np.maximum(0.0, sla.eigh((B + B.T) / 2, eigvals_only=True)))[::-1]
    # step 9 (D2 C2 input)
    Xc = x - x.mean(axis=0)
    C = Xc.T @ Xc / n
    C = (C + C.T) / 2
    lam_c = sla.eigh(C, eigvals_only=True)[::-1]
    return {
        "N": N,
        "lam": lam.copy(),
        "lam_centred": lam_c.copy(),
        "a": a.copy(),
        "c": c,
        "r": r,
        "a_all": a_all.copy(),
        "gamma_data": gamma.copy(),
        "n_valid": n_valid,
        "n_excluded": N - n_valid,
        "decoupling_residual": dec,
        "n_negative_c": int(np.count_nonzero(c < 0.0)),
    }


# --------------------------------------------------------------------------- predictor side (D5-D7)


def init_draws(recipe, n_draws, rng):
    """07 D6: per draw, W_in (d_pred × d_fam) then W_out (d_fam × d_pred), 0.02·N(0,1)."""
    d_fam, d_pred = recipe.d_fam, recipe.pred_dim
    pp = recipe.init["pred_proj"]
    std = pp["std"]
    assert std == 0.02
    out = []
    for _ in range(n_draws):
        w_in = std * rng.standard_normal((d_pred, d_fam))
        w_out = std * rng.standard_normal((d_fam, d_pred))
        assert np.abs(w_in).max() < 2 and np.abs(w_out).max() < 2  # unscaled draws
        out.append((w_in, w_out))
    return out


def predictor_matrices(recipe, n_draws, gain):
    rng = np.random.default_rng(0)  # fresh per backbone (D6; pipeline.yaml: per cell)
    mats = []
    for w_in, w_out in init_draws(recipe, n_draws, rng):
        w_in = gain * w_in  # each factor scaled once, then multiplied (D6)
        w_out = gain * w_out
        mats.append(w_out @ w_in)
    return np.stack(mats)


def pred_side(w_p, p_tgt):
    """07 §7.1 pred_side_from_matrices, steps 1-3."""
    assert w_p.dtype == np.float64 and w_p.ndim == 3 and w_p.shape[1] == w_p.shape[2]
    nd, d, _ = w_p.shape
    s = np.empty((nd, d))
    t = np.empty((nd, d))
    ov = np.empty((nd, d))
    nex = np.empty(nd, dtype=np.int64)
    srad = np.empty(nd)
    for i in range(nd):
        si = sla.svd(w_p[i], compute_uv=False, lapack_driver="gesdd")
        excl = si <= EXCL * si[0]
        with np.errstate(divide="ignore", over="ignore"):
            ti = p_tgt / si
        ti[excl] = np.nan
        U, _, Vh = sla.svd(w_p[i], lapack_driver="gesdd")
        # AMBIG-OV: |U[:, l] · Vh[l, :]| as an explicit per-mode dot product
        oi = np.array([abs(float(U[:, l] @ Vh[l, :])) for l in range(d)])
        oi[excl] = np.nan
        s[i], t[i], ov[i] = si, ti, oi
        nex[i] = int(excl.sum())
        srad[i] = float(np.max(np.abs(sla.eigvals(w_p[i]))) / si[0])
    return {"s": s, "t": t, "overlap": ov, "n_excluded": nex, "p_tgt": p_tgt, "srad": srad}


# --------------------------------------------------------------------------- per-draw stats (D1, D8)


def count_pairs(r, tv, thresh):
    """D1 exact semantics, materialized brute force: int((r[:,None]*t[None,:] > thresh).sum())."""
    return int((r[:, None] * tv[None, :] > thresh).sum())


def draw_stats(r, tv, N, d_fam):
    prod = r[:, None] * tv[None, :]
    U = prod > THRESH
    cnt = int(U.sum())
    pi_k = int(U.any(axis=1).sum())
    pi_l = int(U.any(axis=0).sum())
    mu_max_mat = float(prod.max())
    mu_max_fl = float(r.max() * tv.max())
    assert mu_max_mat == mu_max_fl, (mu_max_mat, mu_max_fl)  # D8: monotone rounding
    return {
        "count": cnt,
        "eps_lo": count_pairs(r, tv, 1.0 - EPS),
        "eps_hi": count_pairs(r, tv, 1.0 + EPS),
        "mu_max": mu_max_fl,
        "r_tight": min(pi_l, pi_k, d_fam, N),
    }


def cell_summary(ds, ps, d_fam):
    r, t, s, ov = ds["r"], ps["t"], ps["s"], ps["overlap"]
    N, nv = ds["N"], ds["n_valid"]
    nd = t.shape[0]
    counts, lo, hi, fr, mm, rt, L = [], [], [], [], [], [], []
    ceq, feq, mmeq, fray = [], [], [], []
    for i in range(nd):
        valid = ~np.isnan(t[i])
        tv = t[i][valid]
        Li = int(valid.sum())
        st = draw_stats(r, tv, N, d_fam)
        counts.append(st["count"])
        lo.append(st["eps_lo"])
        hi.append(st["eps_hi"])
        fr.append(st["count"] / (nv * Li))
        mm.append(st["mu_max"])
        rt.append(st["r_tight"])
        L.append(Li)
        # I.8 readout (D9): s_eq = s / s[:, :1]; t_eq = p_tgt / s_eq; NaN where D7 excludes
        s_eq = s[i] / s[i, 0]
        with np.errstate(divide="ignore", over="ignore"):
            teq = ps["p_tgt"] / s_eq
        teqv = teq[valid]
        ce = count_pairs(r, teqv, THRESH)
        ceq.append(ce)
        feq.append(ce / (nv * Li))
        mmeq.append(float(r.max() * teqv.max()))
        # Rayleigh readout (R5): t^R = t · overlap
        tR = (t[i] * ov[i])[valid]
        fray.append(count_pairs(r, tR, THRESH) / (nv * Li))
    counts_a = np.asarray(counts, dtype=np.int64)
    fr_a = np.asarray(fr)
    n_modes = float(np.mean([nv * Li for Li in L]))  # AMBIG-NMODES: np.mean of the int products
    out = {
        "unstable_count": float(np.mean(counts_a)),
        "unstable_count_sd": float(np.std(counts_a)),  # population, ddof 0
        "unstable_count_min": int(counts_a.min()),
        "unstable_count_max": int(counts_a.max()),
        "counts_per_draw": [int(v) for v in counts],
        "unstable_count_eps_lo": float(np.mean(lo)),
        "unstable_count_eps_hi": float(np.mean(hi)),
        "frac_unstable": float(np.mean(fr_a)),
        "frac_unstable_sd": float(np.std(fr_a)),
        "mu_max": float(np.mean(mm)),
        "mu_max_min": float(np.min(mm)),
        "mu_max_max": float(np.max(mm)),
        "r_tight_tilde": float(np.mean(rt)),
        "r_tight_tilde_min": int(np.min(rt)),
        "r_tight_tilde_max": int(np.max(rt)),
        "n_excluded_pred": [int(v) for v in ps["n_excluded"]],
        "unstable_count_eq": float(np.mean(ceq)),
        "frac_unstable_eq": float(np.mean(feq)),
        "mu_max_eq": float(np.mean(mmeq)),
        "frac_unstable_rayleigh": float(np.mean(fray)),
        "n_valid_data": nv,
        "n_excluded_data": ds["n_excluded"],
        "n_negative_c": ds["n_negative_c"],
        "decoupling_residual": ds["decoupling_residual"],
        "n_modes": n_modes,
        "n_excluded": float(N * d_fam - n_modes),
        "r_modes": [float(v) for v in r],
        "t_modes_per_draw": [[None if np.isnan(v) else float(v) for v in row] for row in t],
        "p_tgt": ps["p_tgt"],
        "lam_centred": [float(v) for v in ds["lam_centred"]],
        "spectral_radius_over_smax": [float(v) for v in ps["srad"]],
        "overlap_median": float(np.nanmedian(ov)),
    }
    return out, fr_a


def upstream_sorted(ds, ps):
    """07 D1 six-step sorted recipe (report-only, anchor-row cells only)."""
    a = ds["a_all"]
    g = ds["gamma_data"]
    cnts, tots, fracs = [], [], []
    for si in ps["s"]:
        p = si * si  # AMBIG-S2: s² as s*s (== s**2 in IEEE)
        q = ps["p_tgt"] * si
        sig = np.sort(np.outer(a, p).ravel())[::-1]
        gam = np.sort(np.outer(g, q).ravel())[::-1]
        valid = sig > UPSTREAM_FLOOR
        assert valid.any()
        mu = gam[valid] / sig[valid]
        c = int(np.count_nonzero(mu > 1.0))
        tot = int(valid.sum())
        cnts.append(c)
        tots.append(tot)
        fracs.append(c / tot)
    return {
        "upstream_sorted_count": float(np.mean(cnts)),
        "upstream_sorted_total": float(np.mean(tots)),
        "upstream_sorted_frac": float(np.mean(fracs)),
    }


# --------------------------------------------------------------------------- controls C1, C2


def c1_log_size(n_train):
    assert isinstance(n_train, int) and not isinstance(n_train, bool) and n_train >= 1
    return math.log10(n_train)


def c2_spectral_slope(lam):
    """04 §6: OLS slope of log λ_i on log i, i = 1..min(64, #nonzero); closed form, math.fsum."""
    lam = np.asarray(lam, dtype=np.float64)
    assert np.all(np.diff(lam) <= 0), "descending spectrum required"
    nz = int(np.count_nonzero(lam > EXCL * lam[0]))
    R = min(64, nz)
    assert R >= 2
    xs = [math.log(i) for i in range(1, R + 1)]  # AMBIG-C2LOG: natural log, math.log
    ys = [math.log(float(v)) for v in lam[:R]]
    xb = math.fsum(xs) / R
    yb = math.fsum(ys) / R
    num = math.fsum((x - xb) * (y - yb) for x, y in zip(xs, ys))
    den = math.fsum((x - xb) ** 2 for x in xs)
    return num / den


# --------------------------------------------------------------------------- hashes (undefined in 07)


def sha_subsample(x):
    # AMBIG-HASH1: sha256 of the flattened float64 C-order subsample bytes
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()


def sha_moments(rho, P):
    # AMBIG-HASH2: sha256 of token-level ρ bytes followed by P bytes (float64, C order)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(rho, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(P, dtype=np.float64).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- main


def geo_mean(v):
    v = np.asarray(v, dtype=np.float64)
    assert np.all(np.isfinite(v)) and np.all(v > 0)
    return float(np.exp(np.mean(np.log(v))))


def main():
    pipe, fx, n_init = load_config()
    seeds = pipe["seeds"]
    n_mask = pipe["n_mask_draws"]
    recipes = {b: load_recipe(b, REPO / "configs/backbones") for b in ("b1", "b2", "b3")}
    pool = fx["pool"]

    cells = {}  # cell_id -> dict of output fields
    inner = {}  # cell_id -> unexported intermediates
    anchor_slug = fx["anchor"]
    anchor_r = None

    for row in pool:
        slug = row["slug"]
        data_slug = row.get("data", slug)
        x, tspec, n_train = load_subsample(data_slug, row["tokenizer"])
        rho, P, p_tgt = mask_side(row["mask"], seeds["mask"], n_mask)
        cti = coord_token_index(tspec)
        assert MASK_SPECS[row["mask"]].n_tokens == tspec.n_tokens
        mm, mo = expand(rho, P, cti)
        ds = data_side(x, mm, mo)
        if slug == anchor_slug:
            anchor_r = ds["r"]
        rep = None
        if row.get("grid") == "mask":
            rho2, P2, p2 = mask_side(row["mask"], seeds["mask_replicate"], n_mask)
            mm2, mo2 = expand(rho2, P2, cti)
            rep = (data_side(x, mm2, mo2), p2)
        c1 = c1_log_size(n_train)
        c2 = c2_spectral_slope(ds["lam_centred"])
        gain = float(row.get("gain", 1.0))
        for b in row["backbones"]:
            rec = recipes[b]
            wp = predictor_matrices(rec, n_init, gain)
            ps = pred_side(wp, p_tgt)
            summ, fr = cell_summary(ds, ps, rec.d_fam)
            cid = f"{slug}__{b}"
            summ.update(
                cell_id=cid,
                dataset=slug,  # AMBIG-DATASET: the pool slug, not the data slug
                backbone=b,
                domain=row["domain"],
                role=row["role"],
                pred_init_gain=gain,
                c1_log_size=c1,
                c2_spectral_slope=c2,
                mu_subsample_sha256=sha_subsample(x),
                mask_moments_sha256=sha_moments(rho, P),
            )
            if row["role"] == "anchor":
                summ.update(upstream_sorted(ds, ps))
            if rep is not None:
                ds2, p2 = rep
                ps2 = pred_side(wp, p2)  # AMBIG-REP-PTGT: replicate's own realized p_tgt
                s2, _ = cell_summary(ds2, ps2, rec.d_fam)
                summ["frac_unstable_replicate"] = s2["frac_unstable"]
            cells[cid] = summ
            inner[cid] = {"r": ds["r"], "t": ps["t"], "s": ps["s"], "fr": fr, "row": row}

    # ---- side ablations (D10, D11)
    grid = sorted(c for c in cells if cells[c]["role"] == "primary")
    tcat = np.concatenate([inner[c]["t"][~np.isnan(inner[c]["t"])] for c in grid])
    rcat = np.concatenate([inner[c]["r"] for c in grid])
    t_bar = geo_mean(tcat)
    r_bar = geo_mean(rcat)
    T_b = {}
    for b in ("b1", "b2", "b3"):
        gc = [c for c in grid if cells[c]["backbone"] == b]
        s0 = inner[gc[0]]["s"]
        for c in gc[1:]:
            assert np.array_equal(inner[c]["s"], s0)
        sv = s0[~(s0 <= EXCL * s0[:, :1])]  # valid modes, (draw, mode) row-major
        T_b[b] = geo_mean(0.5 / sv)  # AMBIG-TB: log of 0.5/s, not log 0.5 - log s
    for c, summ in cells.items():
        r, t = inner[c]["r"], inner[c]["t"]
        summ["data_side_only"] = int(np.count_nonzero(r * t_bar > THRESH))
        per = [int(np.count_nonzero(r_bar * row[~np.isnan(row)] > THRESH)) for row in t]
        summ["pred_side_only"] = float(np.mean(per))
        summ["pred_factor_scalar"] = T_b[summ["backbone"]]
        summ["t_bar"] = t_bar
        summ["r_bar"] = r_bar

    # ---- H2 (D13 θ*)
    doms = {}
    for c in grid:
        doms.setdefault(cells[c]["domain"], []).append(c)
    theta = {
        d: float(np.median(np.asarray([cells[c]["frac_unstable"] for c in cs], dtype=np.float64)))
        for d, cs in doms.items()
    }
    for c, summ in cells.items():
        d = summ["domain"]
        if d in ("ts", "audio", "tab"):
            summ["theta_star_domain"] = theta[d]
            summ["h2_predicted_positive"] = bool(summ["frac_unstable"] >= theta[d])
        else:
            summ["theta_star_domain"] = None
            summ["h2_predicted_positive"] = None

    # ---- degeneracy report (D9)
    dcells = [
        {
            "cell_id": c,
            "frac_unstable": cells[c]["frac_unstable"],
            "unstable_count": cells[c]["unstable_count"],
            "saturated": bool(cells[c]["frac_unstable"] >= SAT),
            "zero": bool(cells[c]["unstable_count"] == 0.0),
        }
        for c in grid
    ]
    sat = sorted(x["cell_id"] for x in dcells if x["saturated"])
    zer = sorted(x["cell_id"] for x in dcells if x["zero"])
    nc = len(grid)
    degen = {
        "n_cells": nc,
        "saturation_statistic": "frac_unstable",
        "saturation_threshold": SAT,
        "cells": dcells,
        "n_saturated": len(sat),
        "n_zero": len(zer),
        "saturated_cells": sat,
        "zero_cells": zer,
        "all_saturated": len(sat) == nc,
        "all_zero": len(zer) == nc,
        "trigger_fires": len(sat) == nc or len(zer) == nc,
        "n_distinct": {
            k: len({"%.12g" % cells[c][k] for c in grid})
            for k in ("unstable_count", "frac_unstable", "mu_max")
        },
        "frac_unstable_range": [
            min(cells[c]["frac_unstable"] for c in grid),
            max(cells[c]["frac_unstable"] for c in grid),
        ],
        "frac_unstable_eq_range": [
            min(cells[c]["frac_unstable_eq"] for c in grid),
            max(cells[c]["frac_unstable_eq"] for c in grid),
        ],
    }

    # ---- smoke pair (D13)
    gain_rows = sorted((r for r in pool if r.get("grid") == "gain"), key=lambda r: r["gain"])
    sgrid = []
    for r in gain_rows:
        c = cells[f"{r['slug']}__b1"]
        if c["unstable_count_max"] == 0:
            cls = "zero"
        elif c["unstable_count_min"] >= 1:
            cls = "positive"
        else:
            cls = "mixed"
        sgrid.append(
            {
                "slug": r["slug"],
                "key": r["key"],
                "gain": float(r["gain"]),
                "nominal_std": float(r["nominal_std"]),
                "class": cls,
                "unstable_count": c["unstable_count"],
                "unstable_count_min": c["unstable_count_min"],
                "unstable_count_max": c["unstable_count_max"],
                "frac_unstable": c["frac_unstable"],
                "mu_max": c["mu_max"],
            }
        )
    zeros = [e for e in sgrid if e["class"] == "zero"]
    poss = [e for e in sgrid if e["class"] == "positive"]
    pair, esc = None, None
    if not zeros:
        esc = "no_zero_setting"
    else:
        lo_e = min(zeros, key=lambda e: e["gain"])
        hi_e = max(poss, key=lambda e: e["gain"]) if poss else None
        checks = []
        checks.append(sgrid[0]["gain"] == 1.0 and sgrid[0]["class"] == "positive")
        ok2 = hi_e is not None and all(
            e["class"] == "zero" for e in sgrid if e["gain"] > lo_e["gain"]
        ) and all(e["class"] == "positive" for e in sgrid if e["gain"] < hi_e["gain"])
        checks.append(ok2)
        between = [e for e in sgrid if hi_e and hi_e["gain"] < e["gain"] < lo_e["gain"]]
        checks.append(len(between) <= 1 and all(e["class"] == "mixed" for e in between))
        mus = [e["mu_max"] for e in sgrid]
        checks.append(all(mus[i] > mus[i + 1] for i in range(len(mus) - 1)))
        rr = [cells[f"{r['slug']}__b1"] for r in gain_rows]
        checks.append(
            all(x["r_modes"] == rr[0]["r_modes"] and x["p_tgt"] == rr[0]["p_tgt"] for x in rr)
        )
        bad = [i + 1 for i, ok in enumerate(checks) if not ok]
        if bad:
            esc = f"order_check_failed:{bad[0]}"
        else:
            pair = {
                "mulo": lo_e["slug"],
                "muhi": hi_e["slug"],
                "mulo_gain": lo_e["gain"],
                "muhi_gain": hi_e["gain"],
            }
    # mask-grid readout
    mrows = [r for r in pool if r.get("grid") == "mask"]
    mcells = [(r["context_ratio"], f"{r['slug']}__b1", r["slug"]) for r in mrows]
    fmin = min(cells[c]["frac_unstable"] for _, c, _ in mcells)
    fmax = max(cells[c]["frac_unstable"] for _, c, _ in mcells)
    lo_m = min((x for x in mcells if cells[x[1]]["frac_unstable"] == fmin), key=lambda x: x[0])
    hi_m = max((x for x in mcells if cells[x[1]]["frac_unstable"] == fmax), key=lambda x: x[0])
    dd = inner[hi_m[1]]["fr"] - inner[lo_m[1]]["fr"]
    se = float(np.std(dd, ddof=1) / math.sqrt(len(dd)))  # AMBIG-SE: √n_draws (8 here), not √64
    md = float(np.mean(dd))
    frl = cells[lo_m[1]]["frac_unstable_replicate"]
    frh = cells[hi_m[1]]["frac_unstable_replicate"]
    readout = {
        "lo": lo_m[2],  # AMBIG-LOHI: reported as the pool slug
        "hi": hi_m[2],
        "mean_diff": md,
        "se_diff": se,
        "frac_rep_lo": frl,
        "frac_rep_hi": frh,
        "separated": bool(md > 3 * se and frh > frl),
    }
    smoke = {
        "grid": sgrid,
        "r_max": float(anchor_r.max()),
        "pair": pair,
        "escalation": esc,
        "mask_grid_readout": readout,
    }

    OUT.write_text(
        json.dumps(
            {"cells": cells, "degeneracy_report": degen, "smoke_pair": smoke, "theta": theta},
            sort_keys=True,
            indent=1,
        )
    )
    print(f"wrote {len(cells)} cells -> {OUT}")
    print("theta", theta, "t_bar", t_bar, "r_bar", r_bar, "T_b", T_b)
    print("pair", pair, "escalation", esc)


if __name__ == "__main__":
    main()
