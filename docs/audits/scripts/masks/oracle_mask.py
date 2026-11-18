"""Clean-room oracle for jepa_mu.data.masks, written from the spec only.

Sources (and only these): 01-model.md §3.2; 07-mu-estimator.md D3, D5 (p_tgt), D13,
§2.3 and §6.3 (incorporated by D13/§7 by reference), §7 contract rows; 03-data.md §1b.1 R5,
§1b.4, §1b.5, §3.1-§3.3 mask rows; 99-redteam-report.md §6.4-§6.5 mask lines.

Every RNG primitive below is a *choice* where the spec names only a distribution.
Each such choice is tagged CHOICE(...) and exposed through a `variant` dict so the
stream can be varied without editing the code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


# ----------------------------------------------------------------------------- helpers
def round_half_up(x) -> int:
    """floor(x + 1/2), exact (Fraction), so 15.5 -> 16 and 11.5 -> 12."""
    return int(math.floor(Fraction(x) + Fraction(1, 2)))


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str  # ts_span | spec_block | tab_subset | multiblock
    n_tokens: int
    p: dict


def _ts(name, steps, channels=1):
    mt = round_half_up(Fraction(steps, 2))
    return Spec(name, "ts_span", steps * channels,
                dict(channels=channels, steps=steps, masked_steps=mt, span_p=0.25, span_max=8))


def _au(name):
    return Spec(name, "spec_block", 64, dict(height=8, width=8, block_h=4, block_w=4, n_blocks=2))


def _tab(name, f):
    return Spec(name, "tab_subset", f, dict(n_masked=round_half_up(Fraction(f, 2))))


def _mb(name, enc):
    return Spec(name, "multiblock", 64,
                dict(height=8, width=8, enc_scale=enc, pred_scale=(0.15, 0.2),
                     pred_aspect=(0.75, 1.5), n_pred=4, min_keep=4, batch=256))


ANCHOR_ENC = (0.8, 0.9)
# Built from the docs (03 §1b.2/§1b.4/§1b.5, 07 D13), NOT from production's MASK_SPECS.
ORACLE_SPECS: dict[str, Spec] = {}
for s in [
    _ts("forda", 31), _ts("elecdev", 12), _ts("pendigits", 8, 2),
    _au("sc35"), _au("audiomnist"),
    _tab("adult", 14), _tab("helena", 27), _tab("jannis", 54),
    _mb("cifar100", ANCHOR_ENC),
    _ts("starlightcurves", 64), _ts("wafer", 19), _ts("twopatterns", 16), _ts("crop", 23),
    _ts("melbournepedestrian", 12), _ts("spokenarabicdigits", 23, 13),
    _au("sc35b"), _au("sc35c"), _au("sc11"),
    _tab("higgs", 28), _tab("aloi", 128),
    _mb("cifar100ctx20", (0.15, 0.25)), _mb("cifar100ctx30", (0.25, 0.35)),
    _mb("cifar100ctx40", (0.35, 0.45)), _mb("cifar100ctx50", (0.45, 0.55)),
    _mb("cifar100ctx60", (0.55, 0.65)), _mb("cifar100ctx70", (0.65, 0.75)),
    _mb("cifar100ctx85", ANCHOR_ENC),
] + [_mb(f"cifar100pis{d}", ANCHOR_ENC) for d in
     ("0002", "0005", "0010", "0020", "0050", "0080", "0100", "0200", "0500", "1000")]:
    ORACLE_SPECS[s.name] = s

DEFAULT_VARIANT = dict(
    geom="numpy_geometric",   # CHOICE: ell via rng.geometric(p), redraw while > span_max
    ts_start="integers",      # CHOICE: start via rng.integers(0, S - ell + 1)
    au_corner="rc_integers",  # CHOICE: per block rng.integers(0,5) row then col; both blocks redrawn on overlap
    tab="choice",             # CHOICE: rng.choice(F, k, replace=False)
    u="float64",              # CHOICE: u_pred, u_enc = rng.random() (float64)
    pos="top_left",           # CHOICE: top = rng.integers(0, H-h), then left = rng.integers(0, W-w)
    sample_batches="one_batch_of_n",  # CHOICE: multiblock sample(n) = one batch of n
)


# ----------------------------------------------------------------------------- TS span
def _draw_ell(rng, p, lmax, v, trace):
    while True:
        if v["geom"] == "numpy_geometric":
            ell = int(rng.geometric(p))
        elif v["geom"] == "inverse_cdf":
            u = rng.random()
            ell = int(math.floor(math.log1p(-u) / math.log1p(-p))) + 1
        else:
            raise ValueError(v["geom"])
        if trace is not None:
            trace["raw_ell"].append(ell)
        if ell <= lmax:
            return ell


def ts_span_one(rng, prm, v=DEFAULT_VARIANT, trace=None):
    S, C, mt = prm["steps"], prm["channels"], prm["masked_steps"]
    covered = np.zeros(S, dtype=bool)
    count = 0
    while count < mt:
        ell = _draw_ell(rng, prm["span_p"], prm["span_max"], v, trace)
        if v["ts_start"] == "integers":
            start = int(rng.integers(0, S - ell + 1))
        else:
            raise ValueError(v["ts_start"])
        if covered[start:start + ell].any():
            if trace is not None:
                trace["rejected"] += 1
            continue
        take = min(ell, mt - count)
        if trace is not None:
            trace["placed_ell"].append(ell)
            trace["trimmed"] += int(take < ell)
        covered[start:start + take] = True
        count += take
    target = np.tile(covered, C)  # token index = S*c + t
    return target


# ----------------------------------------------------------------------------- audio blocks
def spec_block_one(rng, prm, v=DEFAULT_VARIANT):
    H, W, bh, bw, nb = prm["height"], prm["width"], prm["block_h"], prm["block_w"], prm["n_blocks"]
    while True:
        m = np.zeros((H, W), dtype=bool)
        ok = True
        corners = []
        for _ in range(nb):
            if v["au_corner"] == "rc_integers":
                r = int(rng.integers(0, H - bh + 1)); c = int(rng.integers(0, W - bw + 1))
            elif v["au_corner"] == "cr_integers":
                c = int(rng.integers(0, W - bw + 1)); r = int(rng.integers(0, H - bh + 1))
            elif v["au_corner"] == "flat25":
                k = int(rng.integers(0, (H - bh + 1) * (W - bw + 1))); r, c = divmod(k, W - bw + 1)
            elif v["au_corner"] == "size2":
                r, c = (int(x) for x in rng.integers(0, H - bh + 1, size=2))
            else:
                raise ValueError(v["au_corner"])
            corners.append((r, c))
        for r, c in corners:
            if m[r:r + bh, c:c + bw].any():
                ok = False
                break
            m[r:r + bh, c:c + bw] = True
        if ok:
            return m.ravel()


# ----------------------------------------------------------------------------- tabular
def tab_subset_one(rng, n_tokens, prm, v=DEFAULT_VARIANT):
    k = prm["n_masked"]
    t = np.zeros(n_tokens, dtype=bool)
    if v["tab"] == "choice":
        idx = rng.choice(n_tokens, size=k, replace=False)
    elif v["tab"] == "permutation":
        idx = rng.permutation(n_tokens)[:k]
    elif v["tab"] == "argsort_random":
        idx = np.argsort(rng.random(n_tokens), kind="stable")[:k]
    elif v["tab"] == "choice_noshuffle":
        idx = rng.choice(n_tokens, size=k, replace=False, shuffle=False)
    else:
        raise ValueError(v["tab"])
    t[idx] = True
    return t


# ----------------------------------------------------------------------------- multiblock
def block_size(u: float, scale, aspect, H=8, W=8):
    """07 D13 step 1 / §2.3 lines 57-69, in Python float64 arithmetic."""
    s = scale[0] + u * (scale[1] - scale[0])
    max_keep = int(H * W * s)
    a = aspect[0] + u * (aspect[1] - aspect[0])
    h = int(round(math.sqrt(max_keep * a)))
    w = int(round(math.sqrt(max_keep / a)))
    while h >= H:
        h -= 1
    while w >= W:
        w -= 1
    return h, w


_BLOCK_CACHE: dict = {}


def _block_bits(top, left, h, w, W=8):
    key = (top, left, h, w)
    b = _BLOCK_CACHE.get(key)
    if b is None:
        b = 0
        for r in range(top, top + h):
            for c in range(left, left + w):
                b |= 1 << (r * W + c)
        _BLOCK_CACHE[key] = b
    return b


def _crop_lowest(bits: int, k: int) -> int:
    out = 0
    while k > 0 and bits:
        low = bits & -bits
        out |= low
        bits ^= low
        k -= 1
    return out


def _pos(rng, H, W, h, w, v):
    if v["pos"] == "top_left":
        top = int(rng.integers(0, H - h)); left = int(rng.integers(0, W - w))
    elif v["pos"] == "left_top":
        left = int(rng.integers(0, W - w)); top = int(rng.integers(0, H - h))
    else:
        raise ValueError(v["pos"])
    return top, left


def multiblock_batch(rng, prm, B, v=DEFAULT_VARIANT, stats=None):
    """One upstream MaskCollator batch. Returns lists of (context_bits, target_union_bits)."""
    H, W = prm["height"], prm["width"]
    if v["u"] == "float64":
        u_pred = float(rng.random()); u_enc = float(rng.random())
    elif v["u"] == "float32":
        u_pred = float(rng.random(dtype=np.float32)); u_enc = float(rng.random(dtype=np.float32))
    else:
        raise ValueError(v["u"])
    ph, pw = block_size(u_pred, prm["pred_scale"], prm["pred_aspect"], H, W)
    eh, ew = block_size(u_enc, prm["enc_scale"], (1.0, 1.0), H, W)
    min_keep, npred = prm["min_keep"], prm["n_pred"]
    full = (1 << (H * W)) - 1
    ctxs, tgts, precrop = [], [], []
    for _ in range(B):
        regions = []
        tunion = 0
        for _k in range(npred):
            # Targets go through the same accept loop, but h*w >= 9 > min_keep, so 1 draw each.
            while True:
                top, left = _pos(rng, H, W, ph, pw, v)
                blk = _block_bits(top, left, ph, pw, W)
                if bin(blk).count("1") > min_keep:
                    break
            regions.append(full & ~blk)
            tunion |= blk
        tries, timeout = 0, 20
        while True:
            top, left = _pos(rng, H, W, eh, ew, v)
            m = _block_bits(top, left, eh, ew, W)
            for k in range(max(npred - tries, 0)):
                m &= regions[k]
            if bin(m).count("1") > min_keep:
                break
            timeout -= 1
            if timeout == 0:
                tries += 1
                timeout = 20
        if stats is not None:
            stats["relax"] += tries
            stats["overlap"] += int((m & tunion) != 0)
        ctxs.append(m)
        tgts.append(tunion)
        precrop.append(bin(m).count("1"))
    kmin = min(precrop)
    ctxs = [_crop_lowest(c, kmin) for c in ctxs]
    if stats is not None:
        stats["sizes"].append((ph, pw, eh, ew))
        stats["precrop_sum"] += precrop[0]
        stats["kmin"].append(kmin)
    return ctxs, tgts


def _bits_to_row(bits, n=64):
    return np.array([(bits >> i) & 1 for i in range(n)], dtype=bool)


# ----------------------------------------------------------------------------- public-like API
def sample(spec: Spec, rng, n: int, v=DEFAULT_VARIANT, stats=None):
    """Returns (context, target), each bool (n, n_tokens)."""
    T = spec.n_tokens
    if spec.kind == "multiblock":
        if v["sample_batches"] == "one_batch_of_n":
            ctxs, tgts = multiblock_batch(rng, spec.p, n, v, stats)
        else:
            raise ValueError(v["sample_batches"])
        ctx = np.array([_bits_to_row(c, T) for c in ctxs]).reshape(n, T)
        tgt = np.array([_bits_to_row(t, T) for t in tgts]).reshape(n, T)
        return ctx, tgt
    tgt = np.zeros((n, T), dtype=bool)
    for i in range(n):
        if spec.kind == "ts_span":
            tgt[i] = ts_span_one(rng, spec.p, v)
        elif spec.kind == "spec_block":
            tgt[i] = spec_block_one(rng, spec.p, v)
        elif spec.kind == "tab_subset":
            tgt[i] = tab_subset_one(rng, T, spec.p, v)
        else:
            raise ValueError(spec.kind)
    return ~tgt, tgt


def mu_draws(spec: Spec, rng, n_draws: int, v=DEFAULT_VARIANT, stats=None):
    """07 D3: per-sample kinds = n independent samples; multiblock = first sample of each of
    n_draws independently simulated batches of spec batch size, sequential stream."""
    if spec.kind != "multiblock":
        return sample(spec, rng, n_draws, v)
    B = spec.p["batch"]
    T = spec.n_tokens
    ctx = np.zeros((n_draws, T), dtype=bool)
    tgt = np.zeros((n_draws, T), dtype=bool)
    for j in range(n_draws):
        cs, ts = multiblock_batch(rng, spec.p, B, v, stats)
        ctx[j] = _bits_to_row(cs[0], T)
        tgt[j] = _bits_to_row(ts[0], T)
    return ctx, tgt


def keep_moments(context: np.ndarray):
    """07 D3: rho = E[m], P = E[m m^T], exact sample means (counts / n in float64)."""
    m = context.astype(np.float64)
    n = m.shape[0]
    cnt1 = context.sum(axis=0, dtype=np.int64)
    cnt2 = context.T.astype(np.int64) @ context.astype(np.int64)
    return cnt1 / n, cnt2 / n


def p_tgt(target: np.ndarray) -> float:
    """07 D5: pooled, float(draws.target.mean())."""
    return float(target.mean())


# ----------------------------------------------------------------------------- exact references
def exact_anchor_target_size_probs(scale=(0.15, 0.2), aspect=(0.75, 1.5), n_grid=2_000_001):
    """Measure of u in [0,1) giving each (h, w), by locating breakpoints on a fine grid then
    bisecting them in float64. Returns {(h, w): prob}."""
    us = np.linspace(0.0, 1.0, n_grid, endpoint=False)
    sizes = [block_size(float(u), scale, aspect) for u in us[::1000]]
    # coarse scan to find transitions, then bisect each
    coarse = us[::1000]
    bps = []
    for i in range(1, len(coarse)):
        if sizes[i] != sizes[i - 1]:
            lo, hi = float(coarse[i - 1]), float(coarse[i])
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if block_size(mid, scale, aspect) == sizes[i - 1]:
                    lo = mid
                else:
                    hi = mid
            bps.append((hi, sizes[i - 1], sizes[i]))
    probs = {}
    prev = 0.0
    cur = block_size(0.0, scale, aspect)
    for bp, a, b in bps:
        probs[a] = probs.get(a, 0.0) + (bp - prev)
        prev, cur = bp, b
    probs[cur] = probs.get(cur, 0.0) + (1.0 - prev)
    return probs, bps


def exact_union_coverage(h, w, H=8, W=8, n=4):
    """E|union of n i.i.d. uniform h x w blocks| / (H*W), positions top in [0, H-h), left in [0, W-w)."""
    pos = [(t, l) for t in range(H - h) for l in range(W - w)]
    # P(token covered) = 1 - (1 - q_tok)^n with q_tok = P(one block covers tok)
    tot = 0.0
    for r in range(H):
        for c in range(W):
            q = sum(1 for (t, l) in pos if t <= r < t + h and l <= c < l + w) / len(pos)
            tot += 1.0 - (1.0 - q) ** n
    return tot / (H * W)


def exact_audio_moments(H=8, W=8, bh=4, bw=4):
    """Uniform over ordered non-overlapping corner pairs (pair rejection)."""
    cs = [(r, c) for r in range(H - bh + 1) for c in range(W - bw + 1)]
    masks = []
    for a in cs:
        for b in cs:
            ma = np.zeros((H, W), bool); ma[a[0]:a[0] + bh, a[1]:a[1] + bw] = True
            mb = np.zeros((H, W), bool); mb[b[0]:b[0] + bh, b[1]:b[1] + bw] = True
            if not (ma & mb).any():
                masks.append(~(ma | mb).ravel())
    ctx = np.array(masks)
    return ctx.mean(0), (ctx.T.astype(float) @ ctx.astype(float)) / len(ctx), len(masks)


def exact_tab_moments(F, k):
    rho = np.full(F, 1 - k / F)
    off = (F - k) * (F - k - 1) / (F * (F - 1))
    P = np.full((F, F), off)
    np.fill_diagonal(P, rho)
    return rho, P
