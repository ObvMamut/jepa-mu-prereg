"""Phase B supplementary probe: production's D1 exact counter at adversarial rounding boundaries,
which the fixture never reaches (eps_lo == count == eps_hi in every fixture cell)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from jepa_mu.mu.aggregate import unstable_count

def brute(r, t, th):
    tv = t[~np.isnan(t)]
    return int((r[:, None] * tv[None, :] > th).sum())

rng = np.random.default_rng(2026)
cases = fails = naive_wrong = 0
for trial in range(300):
    K, L = int(rng.integers(1, 60)), int(rng.integers(1, 300))
    r = np.exp(rng.normal(0, 2, K))
    if trial % 7 == 0:
        r[0] = 0.0
    if trial % 11 == 0:
        r[-1] = 5e-324  # subnormal: thresh / r overflows to inf
    for th in (1.0, 1.0 - 1e-6, 1.0 + 1e-6):
        q = th / r[r > 0]
        adv = np.concatenate([q, np.nextafter(q, 0), np.nextafter(q, np.inf)])
        adv = adv[np.isfinite(adv)]
        t = np.concatenate([np.exp(rng.normal(1, 2, L)), adv, [np.nan] * 3])
        rng.shuffle(t)
        a, b = unstable_count(r, t, th), brute(r, t, th)
        tv = t[~np.isnan(t)]
        with np.errstate(divide="ignore"):
            naive = int((tv[None, :] > (th / r)[:, None]).sum())
        cases += 1
        fails += a != b
        naive_wrong += naive != b
print(f"{cases} cases; production unstable_count != brute force in {fails}; "
      f"naive t > thresh/r differs from brute force in {naive_wrong}")
