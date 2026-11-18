"""Tier 1: parameter-table and bit-for-bit stream comparison, oracle (default variant) vs production."""
import json
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import oracle_mask as O  # noqa: E402
import jepa_mu.data.masks as M  # noqa: E402

out = {"params": {}, "mu_draws": {}, "sample": {}, "moments": {}, "p_tgt": {}, "timing": {}}

# --- parameter table ---------------------------------------------------------------
prod_keys, orc_keys = list(M.MASK_SPECS), list(O.ORACLE_SPECS)
out["keys_equal_set"] = set(prod_keys) == set(orc_keys)
out["keys_only_prod"] = sorted(set(prod_keys) - set(orc_keys))
out["keys_only_oracle"] = sorted(set(orc_keys) - set(prod_keys))
for k in prod_keys:
    ps, os_ = M.MASK_SPECS[k], O.ORACLE_SPECS.get(k)
    pp = dict(ps.params)
    diff = {}
    if os_ is None:
        diff = "missing in oracle"
    else:
        if ps.kind != os_.kind:
            diff["kind"] = (ps.kind, os_.kind)
        if ps.n_tokens != os_.n_tokens:
            diff["n_tokens"] = (ps.n_tokens, os_.n_tokens)
        for kk in set(pp) | set(os_.p):
            if pp.get(kk) != os_.p.get(kk):
                diff[kk] = (pp.get(kk), os_.p.get(kk))
    out["params"][k] = diff or "equal"

# --- round_half_up -------------------------------------------------------------------
rhu = {}
for x in [0.5, 1.5, 2.5, 3.5, 15.5, 11.5, 9.5, 6.0, 7.0, 0.49999999999999994, 2.4999999999999996]:
    rhu[repr(x)] = (M.round_half_up(x), O.round_half_up(x))
out["round_half_up"] = rhu

# --- streams -------------------------------------------------------------------------
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
for k in prod_keys:
    spec_p, spec_o = M.MASK_SPECS[k], O.ORACLE_SPECS[k]
    t0 = time.perf_counter()
    dp = M.mu_draws(spec_p, np.random.default_rng(12345), N)
    tp = time.perf_counter() - t0
    t0 = time.perf_counter()
    co, to = O.mu_draws(spec_o, np.random.default_rng(12345), N)
    to_t = time.perf_counter() - t0
    out["timing"][k] = (round(tp, 2), round(to_t, 2))
    eq_c = bool(np.array_equal(dp.context, co))
    eq_t = bool(np.array_equal(dp.target, to))
    first_bad = None
    if not (eq_c and eq_t):
        bad = np.flatnonzero((dp.context != co).any(1) | (dp.target != to).any(1))
        first_bad = int(bad[0])
    out["mu_draws"][k] = dict(context_equal=eq_c, target_equal=eq_t, first_diff_row=first_bad,
                              n_rows_differ=None if first_bad is None else int(len(bad)))
    # moments
    rp, Pp = M.keep_moments(dp.context)
    ro, Po = O.keep_moments(co)
    rp2, Pp2 = M.context_moments(spec_p, np.random.default_rng(12345), N)
    out["moments"][k] = dict(
        keep_moments_bitequal_on_prod_draws=bool(np.array_equal(rp, O.keep_moments(dp.context)[0])
                                                  and np.array_equal(Pp, O.keep_moments(dp.context)[1])),
        context_moments_eq_keep_moments=bool(np.array_equal(rp, rp2) and np.array_equal(Pp, Pp2)),
        oracle_vs_prod_bitequal=bool(np.array_equal(rp, ro) and np.array_equal(Pp, Po)),
        max_abs_rho=float(np.abs(rp - ro).max()), max_abs_P=float(np.abs(Pp - Po).max()),
    )
    out["p_tgt"][k] = dict(prod=float(dp.target.mean()), oracle=O.p_tgt(to))
    # sample(n) == mu_draws(n) for per-sample kinds; sample(n) small n equality for all
    if spec_p.kind != "multiblock":
        sp = M.sample(spec_p, np.random.default_rng(12345), N)
        out["sample"][k] = dict(sample_eq_mu_draws=bool(np.array_equal(sp.context, dp.context)
                                                         and np.array_equal(sp.target, dp.target)))
        # n calls of 1 == 1 call of n
        r = np.random.default_rng(12345)
        rows = [M.sample(spec_p, r, 1) for _ in range(min(64, N))]
        cat_t = np.concatenate([x.target for x in rows])
        out["sample"][k]["n_calls_of_1_eq_1_call_of_n"] = bool(np.array_equal(cat_t, dp.target[:min(64, N)]))
    else:
        for B in (3, 256):
            sp = M.sample(spec_p, np.random.default_rng(12345), B)
            oc, ot = O.sample(spec_o, np.random.default_rng(12345), B)
            out["sample"].setdefault(k, {})[f"sample_n{B}_equal"] = bool(
                np.array_equal(sp.context, oc) and np.array_equal(sp.target, ot))

print(json.dumps(out, indent=1, default=str))
