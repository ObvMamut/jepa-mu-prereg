"""Quantify the alternative readings of each recorded ambiguity on the fixture (Phase A, still blind).

For each ambiguity, recompute the affected quantity under the other reading(s) and report whether
the fixture can tell the readings apart (difference vs production's %.12g value).
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("oracle", HERE / "oracle.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)

PROD = HERE / "prod/mu-v1/cells"


def prod(cid):
    return json.loads((PROD / f"{cid}.json").read_text())


def rel(a, b):
    d = max(abs(a), abs(b))
    return abs(a - b) / d if d else 0.0


pipe, fx, n_init = O.load_config()
rows = {r["slug"]: r for r in fx["pool"]}
recipes = {b: O.load_recipe(b, O.REPO / "configs/backbones") for b in ("b1", "b2", "b3")}

# ---- AMBIG-HASH1 / HASH2 alternatives
row = rows["fxtsa"]
x, tspec, _ = O.load_subsample("fxtsa", row["tokenizer"])
man = json.loads((O.FIX / "manifests/fxtsa.json").read_text())
p = prod("fxtsa__b1")
subf = O.FIX / "processed/fxtsa" / man["prep_version"] / "mu_subsample.json"
alts1 = {
    "sha256(x float64 bytes) [chosen]": O.sha_subsample(x),
    "manifest split_sha256.mu_subsample": man["split_sha256"]["mu_subsample"],
    "sha256(mu_subsample.json file)": hashlib.sha256(subf.read_bytes()).hexdigest(),
}
print("HASH1 prod:", p["mu_subsample_sha256"][:16])
for k, v in alts1.items():
    print(f"   {k}: {v[:16]} {'== prod' if v == p['mu_subsample_sha256'] else ''}")
rho, P, ptgt = O.mask_side(row["mask"], 12345, 1024)
cti = O.coord_token_index(tspec)
mm, mo = O.expand(rho, P, cti)
draws = O.mu_draws(O.MASK_SPECS[row["mask"]], np.random.default_rng(12345), 1024)
alts2 = {
    "token rho||P [chosen]": O.sha_moments(rho, P),
    "coordinate rho||P": O.sha_moments(mm, mo),
    "P||rho (token)": hashlib.sha256(P.tobytes() + rho.tobytes()).hexdigest(),
    "context bool draws": hashlib.sha256(np.ascontiguousarray(draws.context).tobytes()).hexdigest(),
}
print("HASH2 prod:", p["mask_moments_sha256"][:16])
for k, v in alts2.items():
    print(f"   {k}: {v[:16]} {'== prod' if v == p['mask_moments_sha256'] else ''}")

# ---- AMBIG-M (association) and AMBIG-MATMUL (Σ order): rounding effect on r
ds = O.data_side(x, mm, mo)
n = x.shape[0]
S_alt = (x / n).T @ x
S_alt = (S_alt + S_alt.T) / 2
S = x.T @ x / n
S = (S + S.T) / 2
print("\nSigma: max rel diff (x/n).T@x vs (x.T@x)/n:", float(np.max(np.abs(S_alt - S) / np.abs(S).max())))
S11 = S * mo
SX1 = S * mm[None, :]
a_raw, V = sla.eigh((S11 + S11.T) / 2)
V = V[:, ::-1][:, : ds["n_valid"]]
a = a_raw[::-1][: ds["n_valid"]]
M2 = V.T @ (SX1 @ V)
r2 = np.abs(np.diag(M2)) / a
print("M association: max rel diff of r, (VᵀΣ)V vs Vᵀ(ΣV):", float(np.max(np.abs(r2 - ds["r"]) / ds["r"])),
      " bit-identical:", bool(np.array_equal(r2, ds["r"])))

# ---- AMBIG-SE: √64 vs √n_draws for the mask-grid readout
spo = json.loads((HERE / "prod/mu-v1/smoke_pair.json").read_text())["mask_grid_readout"]
orc = json.loads((HERE / "oracle_out.json").read_text())["smoke_pair"]["mask_grid_readout"]
se8 = orc["se_diff"]
se64 = se8 * math.sqrt(8) / math.sqrt(64)
print(f"\nSE: prod {spo['se_diff']!r}; sqrt(n_draws=8) {se8!r} (rel {rel(se8, spo['se_diff']):.2g}); "
      f"literal sqrt(64) {se64!r} (rel {rel(se64, spo['se_diff']):.2g})")

# ---- AMBIG-NONNORMAL: gain rows' spectral radius from own W_p vs from g = 1 draws
for slug in ("fxpis0010", "fxpis1000"):
    g = rows[slug]["gain"]
    w1 = O.predictor_matrices(recipes["b1"], n_init, 1.0)
    wg = O.predictor_matrices(recipes["b1"], n_init, g)
    ps1 = O.pred_side(w1, 0.5)
    psg = O.pred_side(wg, 0.5)
    pp = prod(f"{slug}__b1")
    d_own = max(rel(a, b) for a, b in zip(psg["srad"], pp["spectral_radius_over_smax"]))
    d_g1 = max(rel(a, b) for a, b in zip(ps1["srad"], pp["spectral_radius_over_smax"]))
    s12 = all("%.12g" % a == "%.12g" % b for a, b in zip(ps1["srad"], pp["spectral_radius_over_smax"]))
    print(f"{slug}: srad own-W_p max rel {d_own:.2g}; g=1 reading max rel {d_g1:.2g} (%.12g identical: {s12}); "
          f"overlap_median own {float(np.nanmedian(psg['overlap']))!r} g=1 {float(np.nanmedian(ps1['overlap']))!r} prod {pp['overlap_median']!r}")

# ---- AMBIG-TB: 0.5/s then log vs log 0.5 - log s
w1 = O.predictor_matrices(recipes["b2"], n_init, 1.0)
s = O.pred_side(w1, 0.5)["s"]
sv = s[~(s <= O.EXCL * s[:, :1])]
tb1 = float(np.exp(np.mean(np.log(0.5 / sv))))
tb2 = float(np.exp(math.log(0.5) - np.mean(np.log(sv))))
tb3 = float(np.exp(math.fsum(np.log(0.5 / sv)) / sv.size))
print(f"\nT_b2: 0.5/s {tb1!r}; log0.5-log s {tb2!r}; fsum {tb3!r}; prod {prod('fxtsa__b2')['pred_factor_scalar']!r}")

# ---- AMBIG-DATASET and AMBIG-LOHI are discriminated by the fixture (fxctx30 vs fxanchor)
print("\ndataset field prod for fxctx30__b1:", prod("fxctx30__b1")["dataset"], "; lo/hi prod:", spo["lo"], spo["hi"])

# ---- AMBIG-C2LOG: natural log vs log10 vs np.log
lam = np.asarray(prod("fxtsa__b1")["lam_centred"])
lam_o = np.asarray(ds["lam_centred"])
print("C2 prod:", prod("fxtsa__b1")["c2_spectral_slope"], " oracle natural/math.log:", O.c2_spectral_slope(lam_o))

# ---- AMBIG-PTGT: mean of per-draw fractions vs pooled
for slug in ("fxtsa", "fxtab", "fxtsalt"):
    r_ = rows[slug]
    d = O.mu_draws(O.MASK_SPECS[r_["mask"]], np.random.default_rng(12345), 1024)
    T = d.target.shape[1]
    a1 = float(d.target.mean())
    a2 = float(np.mean(d.target.sum(axis=1) / T))
    print(f"p_tgt {slug}: pooled {a1!r} per-draw-mean {a2!r} equal={a1 == a2}")
