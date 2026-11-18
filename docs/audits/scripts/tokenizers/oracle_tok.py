"""Clean-room tokenizer oracle, written only from the spec.

Sources (the only ones read while writing this file):
  - docs/architecture/01-model.md  sec 2 (2.2 table, tabular width rule, 2.3)
  - docs/architecture/03-data.md   sec 1b (R3, R4a, R4b, R5, R6, 1b.2, 1b.4), sec 3, sec 7
  - docs/architecture/07-mu-estimator.md  D2 (x = tokens concatenated in token order)
  - data/manifests/*.json (published lengths/channels, tabular levels and train counts)

Every choice that the spec does not pin is tagged "AMBIG-n" and listed in AMBIGUITIES.

The oracle is deliberately written as plain loops / explicit index arithmetic rather than
clever reshapes, so that it is an independent second derivation, not a re-typing of a
likely production reshape.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path("/home/mamut/all/programming/JEPA-RESEARCH")
MANIFESTS = ROOT / "data" / "manifests"

# --------------------------------------------------------------------------------------
# 03 sec 1b.2: the 37 pool slugs.
# --------------------------------------------------------------------------------------
TS_SLUGS = [
    "forda", "elecdev", "pendigits", "starlightcurves", "wafer", "twopatterns", "crop",
    "melbournepedestrian", "spokenarabicdigits",
]
AUDIO_SLUGS = ["sc35", "audiomnist", "sc35b", "sc35c", "sc11"]
TAB_SLUGS = ["adult", "helena", "jannis", "higgs", "aloi"]
CTX_SLUGS = [f"cifar100ctx{v}" for v in (20, 30, 40, 50, 60, 70, 85)]
PIS_SLUGS = [f"cifar100pis{v}" for v in
             ("0002", "0005", "0010", "0020", "0050", "0080", "0100", "0200", "0500", "1000")]
IMG_SLUGS = ["cifar100"] + CTX_SLUGS + PIS_SLUGS
ALL_SLUGS = TS_SLUGS + AUDIO_SLUGS + TAB_SLUGS + IMG_SLUGS
assert len(ALL_SLUGS) == 37

# Smoke rows have no data of their own: "as cifar100" (03 sec 1b.4). AMBIG-1.
DATA_SLUG = {s: "cifar100" for s in CTX_SLUGS + PIS_SLUGS}

# 03 sec 1b.4 table, used only as an assertion on the rule-derived geometry.
EXPECTED_1B4 = {
    # slug: (T, width-or-None, N)
    "forda": (31, 16, 496), "elecdev": (12, 8, 96), "pendigits": (16, 1, 16),
    "starlightcurves": (64, 16, 1024), "wafer": (19, 8, 152), "twopatterns": (16, 8, 128),
    "crop": (23, 2, 46), "melbournepedestrian": (12, 2, 24),
    "spokenarabicdigits": (299, 4, 1196),
    "sc35": (64, 16, 1024), "sc35b": (64, 16, 1024), "sc35c": (64, 16, 1024),
    "sc11": (64, 16, 1024), "audiomnist": (64, 16, 1024),
    "adult": (14, None, 88), "helena": (27, 1, 27), "jannis": (54, 1, 54),
    "higgs": (28, 1, 28), "aloi": (128, 1, 128),
    **{s: (64, 48, 3072) for s in IMG_SLUGS},
}

TAB_CAP = 15  # R6: the 15 most frequent train levels keep their own slots


def manifest(slug: str) -> dict:
    return json.loads((MANIFESTS / f"{DATA_SLUG.get(slug, slug)}.json").read_text())


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
def r3_patch(L: int) -> int:
    """03 R3: largest p in {16, 8, 4, 2, 1} with floor(L/p) >= min(12, L)."""
    need = min(12, L)
    for p in (16, 8, 4, 2, 1):
        if L // p >= need:
            return p
    raise ValueError(f"no admissible patch for L={L}")  # unreachable for L >= 1


@dataclass
class OSpec:
    slug: str
    kind: str                       # "ts" | "spec" | "tab" | "img"
    n_tokens: int
    widths: list[int]               # per-token width, token order
    # ts
    C: int = 0
    L: int = 0
    p: int = 0
    T_per_ch: int = 0
    # tab
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    slot_maps: list[np.ndarray] = field(default_factory=list)  # code -> slot, per cat col
    cat_widths: list[int] = field(default_factory=list)

    @property
    def N(self) -> int:
        return int(sum(self.widths))

    @property
    def max_width(self) -> int:
        return int(max(self.widths))


def tab_slot_map(counts: list[int]) -> tuple[np.ndarray, int]:
    """R6 for one categorical column, from its manifest train_level_counts.

    n_levels_train = #codes with train count > 0; width = min(n_levels_train, 15) + 1.
    The (up to) 15 most frequent train levels, ordered by (count desc, code asc), get slots
    0..k-1; every other declared code (rarer, or count 0 = unseen in train) gets the
    pooled slot width-1.
    """
    counts = [int(c) for c in counts]
    seen = [(c, code) for code, c in enumerate(counts) if c > 0]
    n_levels_train = len(seen)
    width = min(n_levels_train, TAB_CAP) + 1
    pooled = width - 1
    ranked = sorted(seen, key=lambda cc: (-cc[0], cc[1]))
    slot = np.full(len(counts), pooled, dtype=np.int64)
    for s, (_, code) in enumerate(ranked[:TAB_CAP]):
        slot[code] = s
    return slot, width


def spec_for(slug: str) -> OSpec:
    if slug not in ALL_SLUGS:
        raise KeyError(slug)
    m = manifest(slug)
    if slug in TS_SLUGS:
        pc = m["published_counts"]
        C, L = int(pc["channels"]), int(pc["length"])
        # R4b: SAD's L is the max train length, asserted equal to the published 93.
        p = r3_patch(L)
        T = L // p
        sp = OSpec(slug, "ts", n_tokens=C * T, widths=[p] * (C * T), C=C, L=L, p=p,
                   T_per_ch=T)
    elif slug in AUDIO_SLUGS:
        sp = OSpec(slug, "spec", n_tokens=64, widths=[16] * 64)
    elif slug in IMG_SLUGS:
        sp = OSpec(slug, "img", n_tokens=64, widths=[48] * 64)
    else:
        tab = m["tabular"]
        num = list(tab["numeric_columns"])
        cat = list(tab["categorical_columns"])
        maps, cw = [], []
        for col in cat:
            assert len(tab["train_level_counts"][col]) == len(tab["levels"][col])
            sm, w = tab_slot_map(tab["train_level_counts"][col])
            maps.append(sm)
            cw.append(w)
        # 01 sec 2.2 (Flag 18): numeric columns first, then categorical, manifest order.
        sp = OSpec(slug, "tab", n_tokens=len(num) + len(cat), widths=[1] * len(num) + cw,
                   numeric_columns=num, categorical_columns=cat, slot_maps=maps,
                   cat_widths=cw)
    T_exp, w_exp, N_exp = EXPECTED_1B4[slug]
    assert sp.n_tokens == T_exp, (slug, sp.n_tokens, T_exp)
    if w_exp is not None:
        assert set(sp.widths) == {w_exp}, (slug, set(sp.widths))
    assert sp.N == N_exp, (slug, sp.N, N_exp)
    return sp


# --------------------------------------------------------------------------------------
# Tokenize: returns (tokens, valid) with tokens (n, T, max_width) zero-padded on the right
# of each token, valid (T, max_width) bool.  AMBIG-6 (padded container is my choice).
# --------------------------------------------------------------------------------------
def tokenize(sp: OSpec, x: np.ndarray, cat: np.ndarray | None = None):
    n = x.shape[0]
    T, D = sp.n_tokens, sp.max_width
    out_dtype = x.dtype  # AMBIG-5: keep the stored dtype (f32 series/img/num, f16 spec)
    tok = np.zeros((n, T, D), dtype=out_dtype)
    valid = np.zeros((T, D), dtype=bool)
    for k, w in enumerate(sp.widths):
        valid[k, :w] = True

    if sp.kind == "ts":
        assert x.ndim == 3 and x.shape[1] == sp.C and x.shape[2] == sp.L, x.shape
        for c in range(sp.C):
            for t in range(sp.T_per_ch):
                k = sp.T_per_ch * c + t           # token index = T*c + t (R4b.3, 01 2.2)
                tok[:, k, : sp.p] = x[:, c, t * sp.p:(t + 1) * sp.p]  # first p*T kept (R3)
    elif sp.kind == "spec":
        # (n, 32 mel, 32 frame); 8x8 token grid row-major over (mel block, frame block);
        # within a token, (mel, frame) row-major.  AMBIG-3.
        assert x.shape[1:] == (32, 32), x.shape
        for i in range(8):
            for j in range(8):
                k = 8 * i + j
                patch = x[:, 4 * i:4 * i + 4, 4 * j:4 * j + 4]      # (n, 4 mel, 4 frame)
                q = 0
                for a in range(4):
                    for b in range(4):
                        tok[:, k, q] = patch[:, a, b]
                        q += 1
    elif sp.kind == "img":
        # stored (n, 3, 32, 32) CHW; 8x8 grid row-major over (patch row, patch col);
        # within a token, (row, col, channel) with channel fastest -> 48.  AMBIG-4.
        assert x.shape[1:] == (3, 32, 32), x.shape
        for i in range(8):
            for j in range(8):
                k = 8 * i + j
                q = 0
                for a in range(4):
                    for b in range(4):
                        for ch in range(3):
                            tok[:, k, q] = x[:, ch, 4 * i + a, 4 * j + b]
                            q += 1
    else:  # tab
        Fn, Fc = len(sp.numeric_columns), len(sp.categorical_columns)
        assert x.ndim == 2 and x.shape[1] == Fn, x.shape
        if cat is None:
            cat = np.zeros((n, 0), dtype=np.int64)
        assert cat.ndim == 2 and cat.shape == (n, Fc), cat.shape
        for j in range(Fn):
            tok[:, j, 0] = x[:, j]
        for jc in range(Fc):
            k = Fn + jc
            sm = sp.slot_maps[jc]
            w = sp.cat_widths[jc]
            for r in range(n):
                code = int(cat[r, jc])
                # AMBIG-7: a code outside the declared range is "unseen in train" -> pooled.
                s = int(sm[code]) if 0 <= code < len(sm) else w - 1
                tok[r, k, s] = 1
    return tok, valid


def flatten(sp: OSpec, tok: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """07 D2: tokens concatenated in token order; only each token's own width (valid
    coordinates), token-major."""
    n = tok.shape[0]
    parts = []
    for k, w in enumerate(sp.widths):
        parts.append(tok[:, k, :w])
    flat = np.concatenate(parts, axis=1) if parts else np.zeros((n, 0), tok.dtype)
    assert flat.shape == (n, sp.N)
    return np.ascontiguousarray(flat)


def coord_token_index(sp: OSpec) -> np.ndarray:
    """Coordinate -> token index, length N, int64 (AMBIG-8 dtype)."""
    idx = []
    for k, w in enumerate(sp.widths):
        idx.extend([k] * w)
    return np.asarray(idx, dtype=np.int64)


def load_train_head(slug: str, n: int = 512):
    m = manifest(slug)
    ds = DATA_SLUG.get(slug, slug)
    p = ROOT / "data" / "processed" / ds / m["prep_version"] / "train.npz"
    assert p.name == "train.npz"
    d = np.load(p, mmap_mode="r", allow_pickle=False)
    x = np.array(d["x"][:n])
    cat = np.array(d["cat"][:n]) if "cat" in d.files else None
    return x, cat


AMBIGUITIES = {
    1: "Smoke slugs (cifar100ctx*, cifar100pis*): own tokenizer entry vs alias to cifar100.",
    2: "Who reads L/C: the spec table (published length) or the array shape.",
    3: "Spectrogram within-token coordinate order ((mel, frame) row-major assumed) and "
       "which stored axis is mel.",
    4: "Image within-token order (row, col, channel) vs the stored CHW (channel, row, col).",
    5: "Output dtype of tokenize/flatten (kept input dtype).",
    6: "Shape of tokenize's output (padded (n,T,Dmax)+mask vs list vs flat).",
    7: "Tabular code outside the declared level range (pooled vs raise).",
    8: "coord_token_index dtype.",
}


if __name__ == "__main__":
    for s in ALL_SLUGS:
        sp = spec_for(s)
        x, cat = load_train_head(s, 4)
        tok, valid = tokenize(sp, x, cat)
        f = flatten(sp, tok, valid)
        ci = coord_token_index(sp)
        print(f"{s:22s} kind={sp.kind:4s} T={sp.n_tokens:4d} N={sp.N:5d} "
              f"widths={sorted(set(sp.widths))} flat={f.shape} {f.dtype} ci={ci.shape}")
    sp = spec_for("adult")
    print("adult cat widths", sp.cat_widths)
