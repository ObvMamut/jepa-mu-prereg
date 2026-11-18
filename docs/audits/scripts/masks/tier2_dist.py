"""Tier 2: distributional comparison, production vs oracle on INDEPENDENT seeds.

Pre-stated decision rule: every test returns a p-value; a test FAILS iff p < 1e-3, where
families of per-entry tests (tokens, pairs) are Bonferroni-corrected within the family.
Structural (exact) invariants must hold with zero violations.
Seeds: production 100000+i, oracle 200000+i, TS reference 300000+i (i = MASK_SPECS index).
Tabular oracle uses rng.choice (NOT production's permutation) so the test is primitive-blind.
"""
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

sys.path.insert(0, sys.argv[1])
import oracle_mask as O  # noqa: E402
import jepa_mu.data.masks as M  # noqa: E402

ALPHA = 1e-3
V2 = dict(O.DEFAULT_VARIANT)  # tab="choice": deliberately a different primitive from production
N_BIG = {"ts_span": 20000, "spec_block": 20000, "tab_subset": 20000, "multiblock": 10240}
N_TS_REF = 200000


def rng(s):
    return np.random.default_rng(s)


def bonf(pvals):
    pvals = np.asarray(pvals, dtype=float)
    if pvals.size == 0:
        return 1.0, 0
    return float(min(1.0, pvals.min() * pvals.size)), int(pvals.size)


def fisher_counts(a, na, b, nb):
    return stats.fisher_exact([[a, na - a], [b, nb - b]]).pvalue


def chi2_two_sample(xa, xb):
    """2 x K contingency on integer-valued samples; tail-merge bins with expected < 5."""
    vals = np.union1d(np.unique(xa), np.unique(xb))
    ca = np.array([(xa == v).sum() for v in vals]); cb = np.array([(xb == v).sum() for v in vals])
    # merge sparse bins (from both ends inward, simple greedy left-to-right)
    tab = []
    acc = np.zeros(2)
    for i in range(len(vals)):
        acc += (ca[i], cb[i])
        exp_min = acc.sum() * min(len(xa), len(xb)) / (len(xa) + len(xb))
        if exp_min >= 5:
            tab.append(acc.copy()); acc[:] = 0
    if acc.sum() > 0:
        if tab:
            tab[-1] += acc
        else:
            tab.append(acc.copy())
    tab = np.array(tab).T
    if tab.shape[1] < 2:
        return 1.0, int(tab.shape[1])
    return float(stats.chi2_contingency(tab, correction=False).pvalue), int(tab.shape[1])


def chi2_gof(counts, probs):
    counts = np.asarray(counts, float); probs = np.asarray(probs, float)
    exp = counts.sum() * probs
    # merge cells with expected < 5 into one
    small = exp < 5
    if small.any():
        counts = np.append(counts[~small], counts[small].sum()); exp = np.append(exp[~small], exp[small].sum())
    return float(stats.chisquare(counts, exp).pvalue), int(len(counts))


def pair_tests(ca, cb, na, nb, iu):
    """Fisher per upper-triangular entry of the co-keep counts; returns (bonf p, n_tests, n_struct_mismatch)."""
    ps = []
    struct_mm = 0
    for i, j in zip(*iu):
        a, b = int(ca[i, j]), int(cb[i, j])
        fa, fb = a / na, b / nb
        if (fa in (0.0, 1.0)) or (fb in (0.0, 1.0)):
            # treat as structural only if both are degenerate at the same value
            if (a == 0 and b == 0) or (a == na and b == nb):
                continue
        ps.append(fisher_counts(a, na, b, nb))
    return (*bonf(ps),)


def runs(mask_1d):
    out = []
    n = 0
    for x in mask_1d:
        if x:
            n += 1
        elif n:
            out.append(n); n = 0
    if n:
        out.append(n)
    return out


# -------------------------------------------------------------------------- exact references
def trunc_geom_pmf(p=0.25, kmax=8):
    w = np.array([(1 - p) ** (k - 1) * p for k in range(1, kmax + 1)])
    return w / w.sum()


def mb_union_size_pmf():
    """Exact pmf of |union of 4 target blocks| at the anchor: mixture over (3,3) w.p. 16/33 and
    (4,3) w.p. 17/33 (float64-u measure from the oracle's size map), positions uniform."""
    probs, _ = O.exact_anchor_target_size_probs()
    pmf = np.zeros(65)
    for (h, w), pr in probs.items():
        pos = [O._block_bits(t, l, h, w) for t in range(8 - h) for l in range(8 - w)]
        b = np.array(pos, dtype=np.uint64)
        u = (b[:, None, None, None] | b[None, :, None, None] | b[None, None, :, None] | b[None, None, None, :]).ravel()
        # popcount
        cnt = np.zeros(u.shape, dtype=np.int64)
        x = u.copy()
        for _ in range(64):
            cnt += (x & np.uint64(1)).astype(np.int64); x >>= np.uint64(1)
        pmf += pr * np.bincount(cnt, minlength=65) / len(cnt)
    return pmf, probs


ROW7_COL7 = np.array([r * 8 + c for r in range(8) for c in range(8) if r == 7 or c == 7])


def block_cover_ok(union_row, sizes):
    """Necessary condition for 'union of blocks of one size in `sizes`' (valid corners, exclusive bound)."""
    u = union_row.reshape(8, 8)
    for (h, w) in sizes:
        cov = np.zeros((8, 8), bool)
        for t in range(8 - h):
            for l in range(8 - w):
                if u[t:t + h, l:l + w].all():
                    cov[t:t + h, l:l + w] = True
        if np.array_equal(cov, u):
            return True
    return False


def enc_sizes_for(enc):
    p, _ = O.exact_anchor_target_size_probs(scale=enc, aspect=(1.0, 1.0))
    return sorted(p)


def ctx_in_some_enc_block(ctx_row, enc_sizes):
    c = ctx_row.reshape(8, 8)
    for (h, w) in enc_sizes:
        for t in range(8 - h):
            for l in range(8 - w):
                blk = np.zeros((8, 8), bool); blk[t:t + h, l:l + w] = True
                if not (c & ~blk).any():
                    return True
    return False


# -------------------------------------------------------------------------- worker
def work(name):
    keys = list(M.MASK_SPECS)
    i = keys.index(name)
    ps, os_ = M.MASK_SPECS[name], O.ORACLE_SPECS[name]
    kind, T = ps.kind, ps.n_tokens
    n = N_BIG[kind]
    dp = M.mu_draws(ps, rng(100000 + i), n)
    oc, ot = O.mu_draws(os_, rng(200000 + i), n, V2)
    pin = M.mu_draws(ps, rng(12345), 1024)
    pc, pt = dp.context, dp.target
    R = {"name": name, "kind": kind, "n_big": n, "tests": {}, "invariants": {}, "info": {}}
    tests, inv, info = R["tests"], R["invariants"], R["info"]

    # ------------------------------------------------------------ invariants
    def viol(cond):
        return int((~cond).sum())

    for label, C_, T_ in (("pin", pin.context, pin.target), ("big", pc, pt)):
        if kind != "multiblock":
            inv[f"{label}:context==~target"] = viol((C_ == ~T_).all(1))
        if kind == "ts_span":
            S, Cn, mt = os_.p["steps"], os_.p["channels"], os_.p["masked_steps"]
            inv[f"{label}:|target|==C*Mt"] = viol(T_.sum(1) == Cn * mt)
            tt = T_.reshape(-1, Cn, S)
            inv[f"{label}:time_aligned"] = viol((tt == tt[:, :1, :]).all((1, 2)))
        elif kind == "spec_block":
            inv[f"{label}:|target|==32"] = viol(T_.sum(1) == 32)
            allowed = set()
            for a in itertools.product(range(5), range(5)):
                for b in itertools.product(range(5), range(5)):
                    ma = np.zeros((8, 8), bool); ma[a[0]:a[0] + 4, a[1]:a[1] + 4] = True
                    mb = np.zeros((8, 8), bool); mb[b[0]:b[0] + 4, b[1]:b[1] + 4] = True
                    if not (ma & mb).any():
                        allowed.add((ma | mb).ravel().tobytes())
            inv[f"{label}:target_is_two_disjoint_4x4"] = int(sum(r.tobytes() not in allowed for r in T_))
            info["n_distinct_unions_allowed"] = len(allowed)
        elif kind == "tab_subset":
            inv[f"{label}:|target|==k"] = viol(T_.sum(1) == os_.p["n_masked"])
        else:
            inv[f"{label}:|context|>=min_keep+1"] = viol(C_.sum(1) >= 5)
            inv[f"{label}:row7/col7 never context"] = int(C_[:, ROW7_COL7].sum())
            inv[f"{label}:row7/col7 never target"] = int(T_[:, ROW7_COL7].sum())
            tsizes = [(3, 3), (4, 3)]
            sub = slice(0, 2048)
            inv[f"{label}:target=union of one-size blocks (first<=2048)"] = int(sum(not block_cover_ok(r, tsizes) for r in T_[sub]))
            es = enc_sizes_for(os_.p["enc_scale"])
            inv[f"{label}:context within some enc block (first<=2048)"] = int(sum(not ctx_in_some_enc_block(r, es) for r in C_[sub]))
            if os_.p["enc_scale"] == O.ANCHOR_ENC:
                b77 = np.zeros((8, 8), bool); b77[:7, :7] = True; b77 = b77.ravel()
                inv[f"{label}:anchor ctx∩tgt=∅"] = int((C_ & T_).any(1).sum())
                bad = 0
                for c, t in zip(C_, T_):
                    pre = np.flatnonzero(b77 & ~t)
                    exp = np.zeros(64, bool); exp[pre[:c.sum()]] = True
                    bad += int(not np.array_equal(exp, c))
                inv[f"{label}:anchor ctx == lowest-k of (7x7 minus targets)"] = bad
            if os_.p["enc_scale"] in [(0.15, 0.25), (0.25, 0.35), (0.35, 0.45)]:
                inv[f"{label}:|context|==5 exactly"] = viol(C_.sum(1) == 5)

    # multiblock training-mode batch invariants: 64 batches of 256
    if kind == "multiblock":
        r_ = rng(400000 + i)
        bad_len = bad_size = 0
        for _ in range(64):
            s = M.sample(ps, r_, 256)
            bad_len += int(len(set(s.context.sum(1).tolist())) != 1)
            ok = False
            for hw in [(3, 3), (4, 3)]:
                if all(block_cover_ok(t, [hw]) for t in s.target[:32]):
                    ok = True; break
            bad_size += int(not ok)
        inv["sample256: one context length per batch (64 batches)"] = bad_len
        inv["sample256: one target block size per batch (64 batches, first 32 samples)"] = bad_size

    # ------------------------------------------------------------ per-token keep frequency
    ca, cb = pc.sum(0), oc.sum(0)
    p_tok = []
    struct_mm = 0
    for t in range(T):
        if (ca[t] in (0, n)) or (cb[t] in (0, n)):
            if ca[t] == cb[t]:
                continue
            struct_mm += 1
        p_tok.append(fisher_counts(int(ca[t]), n, int(cb[t]), n))
    tests["keep_freq_fisher_bonf"] = bonf(p_tok)
    inv["structural keep-freq mismatches (always/never ctx)"] = struct_mm

    # ------------------------------------------------------------ pair moments, big vs big
    if kind == "ts_span" and os_.p["channels"] > 1:
        S = os_.p["steps"]
        Pa, Pb = pc[:, :S], oc[:, :S]  # time-level (alignment asserted above)
    else:
        Pa, Pb = pc, oc
    Ka = Pa.T.astype(np.int64) @ Pa.astype(np.int64); Kb = Pb.T.astype(np.int64) @ Pb.astype(np.int64)
    iu = np.triu_indices(Pa.shape[1], 1)
    tests["pair_moment_fisher_bonf"] = pair_tests(Ka, Kb, n, n, iu)

    # ------------------------------------------------------------ pinned 1,024 moments vs reference
    rho_pin, P_pin = M.keep_moments(pin.context)
    if kind == "tab_subset":
        rho_ref, P_ref = O.exact_tab_moments(T, os_.p["n_masked"])
        ref = "exact closed form"
    elif kind == "spec_block":
        rho_ref, P_ref, nm = O.exact_audio_moments()
        ref = f"exact enumeration ({nm} ordered pairs)"
    else:
        ref = None
    if ref:
        cnt = np.rint(P_pin * 1024).astype(np.int64)
        iu2 = np.triu_indices(T, 0)
        pv = []
        struct_pin = 0
        for a, b in zip(*iu2):
            pr = float(P_ref[a, b])
            if pr in (0.0, 1.0):
                if cnt[a, b] != round(pr * 1024):
                    struct_pin += 1
                continue
            pv.append(stats.binomtest(int(cnt[a, b]), 1024, pr).pvalue)
        tests["pinned_moments_vs_exact_binom_bonf"] = bonf(pv)
        inv["pinned structural moment mismatches (P_ref in {0,1})"] = struct_pin
        info["pinned_moments_reference"] = ref
        info["pinned_max_abs_dev_P"] = float(np.abs(P_pin - P_ref).max())
        z = (P_pin - P_ref)[iu2] / np.sqrt(np.maximum(P_ref * (1 - P_ref), 1e-300) / 1024)[iu2]
        info["pinned_max_abs_z"] = float(np.abs(z).max())
    else:
        if kind == "ts_span":
            rc, _ = O.mu_draws(os_, rng(300000 + i), N_TS_REF, V2)
            nref = N_TS_REF
            refsrc = f"oracle MC n={N_TS_REF}"
        else:
            rc, nref, refsrc = oc, n, f"oracle MC n={n} (independent seed)"
        if kind == "ts_span" and os_.p["channels"] > 1:
            S = os_.p["steps"]; A_, B_ = pin.context[:, :S], rc[:, :S]
        else:
            A_, B_ = pin.context, rc
        Ka2 = A_.T.astype(np.int64) @ A_.astype(np.int64); Kb2 = B_.T.astype(np.int64) @ B_.astype(np.int64)
        iu2 = np.triu_indices(A_.shape[1], 0)
        pv = []
        for a, b in zip(*iu2):
            x, y = int(Ka2[a, b]), int(Kb2[a, b])
            if (x == 0 and y == 0) or (x == 1024 and y == nref):
                continue
            pv.append(fisher_counts(x, 1024, y, nref))
        tests["pinned_moments_vs_MCref_fisher_bonf"] = bonf(pv)
        info["pinned_moments_reference"] = refsrc
        Pr = Kb2 / nref; Pp = Ka2 / 1024
        se = np.sqrt(Pr * (1 - Pr) / 1024 + Pr * (1 - Pr) / nref)
        with np.errstate(divide="ignore", invalid="ignore"):
            zz = np.where(se > 0, (Pp - Pr) / se, 0.0)
        info["pinned_max_abs_z"] = float(np.abs(zz[iu2]).max())
        info["pinned_max_abs_dev_P"] = float(np.abs(Pp - Pr).max())

    # ------------------------------------------------------------ histograms
    if kind == "ts_span":
        S = os_.p["steps"]
        ra = np.array([L for row in pt[:, :S] for L in runs(row)])
        rb = np.array([L for row in ot[:, :S] for L in runs(row)])
        tests["run_length_chi2_2xK"] = chi2_two_sample(ra, rb)
        na_ = np.array([len(runs(row)) for row in pt[:, :S]]); nb_ = np.array([len(runs(row)) for row in ot[:, :S]])
        tests["runs_per_sample_chi2_2xK"] = chi2_two_sample(na_, nb_)
        st = np.array([np.flatnonzero(row)[0] for row in pt[:, :S]]); sb = np.array([np.flatnonzero(row)[0] for row in ot[:, :S]])
        tests["first_masked_step_chi2_2xK"] = chi2_two_sample(st, sb)
        # oracle self-check: placed ell vs truncated geometric
        r_ = rng(500000 + i)
        tr = {"raw_ell": [], "placed_ell": [], "rejected": 0, "trimmed": 0}
        for _ in range(5000):
            O.ts_span_one(r_, os_.p, V2, tr)
        raw = np.array(tr["raw_ell"])
        acc = raw[raw <= 8]
        pmf = trunc_geom_pmf()
        tests["oracle_selfcheck_accepted_ell_vs_truncgeom_gof"] = chi2_gof(np.bincount(acc, minlength=9)[1:], pmf)
        tests["oracle_selfcheck_P(raw ell<=8)=1-(3/4)^8_binom"] = (float(stats.binomtest(int((raw <= 8).sum()), len(raw), 1 - 0.75 ** 8).pvalue), 1)
        info["oracle_mean_accepted_ell"] = float(acc.mean())
        info["oracle_mean_placed_ell"] = float(np.mean(tr["placed_ell"]))
        info["oracle_reject_per_sample"] = tr["rejected"] / 5000
        info["oracle_trim_frac"] = tr["trimmed"] / 5000
        info["prod_mean_run_length"] = float(ra.mean()); info["oracle_mean_run_length"] = float(rb.mean())
    elif kind == "spec_block":
        allowed = sorted({r.tobytes() for r in ot} | {r.tobytes() for r in pt})
        idx = {b: k for k, b in enumerate(allowed)}
        hp = np.bincount([idx[r.tobytes()] for r in pt], minlength=len(allowed))
        ho = np.bincount([idx[r.tobytes()] for r in ot], minlength=len(allowed))
        tests["union_freq_vs_uniform48_gof"] = chi2_gof(hp, np.full(len(allowed), 1 / len(allowed)))
        tests["union_freq_2x48_chi2"] = (float(stats.chi2_contingency(np.vstack([hp, ho]), correction=False).pvalue), len(allowed))
        info["n_distinct_unions_seen"] = len(allowed)
    elif kind == "tab_subset":
        F, k = T, os_.p["n_masked"]
        h = F // 2
        xa = pt[:, :h].sum(1); xb = ot[:, :h].sum(1)
        support = np.arange(max(0, k - (F - h)), min(k, h) + 1)
        pmf = stats.hypergeom(F, h, k).pmf(support)
        tests["first_half_hypergeom_gof"] = chi2_gof(np.array([(xa == s).sum() for s in support]), pmf)
        tests["first_half_2xK_chi2"] = chi2_two_sample(xa, xb)
        if F == 14:
            codes = (pt.astype(np.int64) << np.arange(F)).sum(1)
            allc = [sum(1 << j for j in c) for c in itertools.combinations(range(F), k)]
            cmap = {c: j for j, c in enumerate(allc)}
            hc = np.bincount([cmap[c] for c in codes], minlength=len(allc))
            tests["adult_subset_freq_vs_uniform3432_gof"] = chi2_gof(hc, np.full(len(allc), 1 / len(allc)))
    else:
        pmf, probs = mb_union_size_pmf()
        ua = pt.sum(1); ub = ot.sum(1)
        sup = np.flatnonzero(pmf > 0)
        tests["target_union_size_vs_exact_pmf_gof"] = chi2_gof(np.array([(ua == s).sum() for s in sup]), pmf[sup])
        tests["target_union_size_2xK_chi2"] = chi2_two_sample(ua, ub)
        tests["context_size_2xK_chi2"] = chi2_two_sample(pc.sum(1), oc.sum(1))
        ova, ovb = int((pc & pt).any(1).sum()), int((oc & ot).any(1).sum())
        tests["ctx∩tgt≠∅ rate fisher"] = (float(fisher_counts(ova, n, ovb, n)), 1)
        fa, fb = pc.mean(1), oc.mean(1)
        tests["context_fraction_welch_t"] = (float(stats.ttest_ind(fa, fb, equal_var=False).pvalue) if fa.std() + fb.std() > 0 else 1.0, 1)
        info["prod_context_fraction"] = float(fa.mean()); info["oracle_context_fraction"] = float(fb.mean())
        info["prod_context_fraction_se"] = float(fa.std(ddof=1) / math.sqrt(n))
        info["prod_ctx_len_range"] = [int(pc.sum(1).min()), int(pc.sum(1).max())]
        info["overlap_rate_prod_oracle"] = [ova / n, ovb / n]
        info["exact_union_mean_frac"] = float((pmf * np.arange(65)).sum() / 64)

    # ------------------------------------------------------------ p_tgt
    p_pin = float(pin.target.mean())
    info["p_tgt_pinned"] = p_pin
    if kind == "multiblock":
        exact = 0.428373  # 07 D5 / 99 §6.5 line 12 (6 d.p.)
        exact_full = info["exact_union_mean_frac"]
        sd_draw = float(pt.mean(1).std(ddof=1))
        z_pin = (p_pin - exact_full) / (sd_draw / math.sqrt(1024))
        tests["p_tgt_pinned_vs_exact_z"] = (float(2 * stats.norm.sf(abs(z_pin))), 1)
        info["p_tgt_pinned_z"] = z_pin
        info["p_tgt_exact_oracle_full"] = exact_full
        info["p_tgt_exact_spec"] = exact
        info["p_tgt_sd_of_1024_mean"] = sd_draw / math.sqrt(1024)
        pb = pt.mean(1); ob = ot.mean(1)
        tests["p_tgt_big_prod_vs_exact_t"] = (float(stats.ttest_1samp(pb, exact_full).pvalue), 1)
        tests["p_tgt_big_prod_vs_oracle_welch"] = (float(stats.ttest_ind(pb, ob, equal_var=False).pvalue), 1)
        info["p_tgt_big_prod"] = float(pb.mean()); info["p_tgt_big_oracle"] = float(ob.mean())
    else:
        if kind == "ts_span":
            num, den = os_.p["masked_steps"], os_.p["steps"]
        elif kind == "spec_block":
            num, den = 32, 64
        else:
            num, den = os_.p["n_masked"], T
        info["p_tgt_exact"] = num / den
        inv["p_tgt_pinned == fl(num/den) (07 D5 'exactly')"] = int(p_pin != num / den)
        inv["p_tgt_big == fl(num/den)"] = int(float(pt.mean()) != num / den)
    R["fails"] = [k for k, v in tests.items() if v[0] < ALPHA]
    R["inv_fails"] = [k for k, v in inv.items() if v != 0]
    return R


if __name__ == "__main__":
    names = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else list(M.MASK_SPECS)
    with ProcessPoolExecutor(max_workers=14) as ex:
        results = list(ex.map(work, names))
    print(json.dumps(results, indent=1, default=float))
