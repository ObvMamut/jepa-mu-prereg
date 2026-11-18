import sys, json
import numpy as np
sys.path.insert(0, sys.argv[1])
import oracle_mask as O
import jepa_mu.data.masks as M
R = lambda: np.random.default_rng(12345)
res = {}
# 1. tabular with permutation: full context/target/moments bit-equal at 1024
V = dict(O.DEFAULT_VARIANT, tab="permutation")
for k in ["adult", "helena", "jannis", "higgs", "aloi"]:
    dp = M.mu_draws(M.MASK_SPECS[k], R(), 1024); c, t = O.mu_draws(O.ORACLE_SPECS[k], R(), 1024, V)
    a = M.keep_moments(dp.context); b = O.keep_moments(c)
    res[f"tab_perm_{k}"] = bool(np.array_equal(dp.context, c) and np.array_equal(dp.target, t)
                                and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
# 2. which single-choice perturbations break the stream (shows each choice is load-bearing)
probes = {"forda": [("geom", "inverse_cdf")], "sc35": [("au_corner", "cr_integers"), ("au_corner", "flat25"), ("au_corner", "size2")],
          "cifar100": [("u", "float32"), ("pos", "left_top")], "cifar100ctx20": [("u", "float32"), ("pos", "left_top")]}
for k, lst in probes.items():
    dp = M.mu_draws(M.MASK_SPECS[k], R(), 64)
    for key, val in lst:
        c, t = O.mu_draws(O.ORACLE_SPECS[k], R(), 64, dict(O.DEFAULT_VARIANT, **{key: val}))
        res[f"perturb_{k}_{key}={val}_still_equal"] = bool(np.array_equal(dp.context, c) and np.array_equal(dp.target, t))
# 3. multiblock sample(n) semantics for n > batch: one batch of n vs ceil(n/256) batches of 256
sp = M.sample(M.MASK_SPECS["cifar100"], R(), 512)
c1, t1 = O.sample(O.ORACLE_SPECS["cifar100"], R(), 512)
r = R(); parts = [O.sample(O.ORACLE_SPECS["cifar100"], r, 256) for _ in range(2)]
c2 = np.concatenate([p[0] for p in parts]); t2 = np.concatenate([p[1] for p in parts])
res["sample512_eq_one_batch_of_512"] = bool(np.array_equal(sp.context, c1) and np.array_equal(sp.target, t1))
res["sample512_eq_two_batches_of_256"] = bool(np.array_equal(sp.context, c2) and np.array_equal(sp.target, t2))
res["sample512_distinct_context_lengths"] = sorted(set(int(x) for x in sp.context.sum(1)))
# 4. n calls of 1 vs 1 call of n, multiblock (expected to differ: crop is per call)
r = R(); one = np.concatenate([M.sample(M.MASK_SPECS["cifar100"], r, 1).context for _ in range(4)])
res["multiblock_sample_4x1_eq_1x4"] = bool(np.array_equal(one, M.sample(M.MASK_SPECS["cifar100"], R(), 4).context))
# 5. mu_draws(n) prefix property: mu_draws(spec, rng, 100) == mu_draws(spec, rng, 1024)[:100]
for k in ["forda", "cifar100", "cifar100ctx20", "adult", "sc35"]:
    a = M.mu_draws(M.MASK_SPECS[k], R(), 100); b = M.mu_draws(M.MASK_SPECS[k], R(), 300)
    res[f"mu_draws_prefix_{k}"] = bool(np.array_equal(a.context, b.context[:100]) and np.array_equal(a.target, b.target[:100]))
# 6. cross-row bit equalities claimed by 03 §1b.2
base = M.mu_draws(M.MASK_SPECS["cifar100"], R(), 1024)
eqs = {}
for k in M.MASK_SPECS:
    if k.startswith("cifar100pis") or k == "cifar100ctx85":
        d = M.mu_draws(M.MASK_SPECS[k], R(), 1024)
        eqs[k] = bool(np.array_equal(d.context, base.context) and np.array_equal(d.target, base.target))
res["equal_to_cifar100"] = eqs
s35 = M.mu_draws(M.MASK_SPECS["sc35"], R(), 1024)
res["audio_rows_equal_sc35"] = {k: bool(np.array_equal(M.mu_draws(M.MASK_SPECS[k], R(), 1024).context, s35.context))
                                for k in ["sc35b", "sc35c", "sc11", "audiomnist"]}
# 7. keep_moments exactness at n not a power of 2 (counts/n): n = 1000, 777
for n in (1000, 777):
    d = M.mu_draws(M.MASK_SPECS["cifar100ctx20"], R(), n)
    a = M.keep_moments(d.context); b = O.keep_moments(d.context)
    res[f"keep_moments_exact_n{n}"] = bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
    res[f"keep_moments_symmetric_n{n}"] = bool(np.array_equal(a[1], a[1].T))
    res[f"keep_moments_diag_eq_rho_n{n}"] = bool(np.array_equal(np.diag(a[1]), a[0]))
# 8. dtype/ shape / input validation behaviour (black box)
res["mu_draws_dtypes"] = [str(base.context.dtype), str(base.target.dtype)]
for bad in (0, -1):
    try:
        M.mu_draws(M.MASK_SPECS["forda"], R(), bad); res[f"mu_draws_n{bad}"] = "no error"
    except Exception as e:
        res[f"mu_draws_n{bad}"] = type(e).__name__ + ": " + str(e)[:120]
print(json.dumps(res, indent=1))
