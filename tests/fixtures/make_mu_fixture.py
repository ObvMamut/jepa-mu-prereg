"""Generate ``tests/fixtures/mu_fixture/``: a small synthetic data root for ``predict --fixture``.

    uv run --frozen python -I tests/fixtures/make_mu_fixture.py            # the committed fixture
    uv run --frozen python -I tests/fixtures/make_mu_fixture.py --out DIR  # anywhere else

What it is. Nine synthetic datasets in the registry's processed layout (03 §7, as implemented):
``manifests/<slug>.json`` and ``processed/<slug>/<prep_version>/`` holding ``{train,val,test}.npz``
(arrays ``x``, ``y`` and, for tabular, ``cat``), ``splits/*.json``, ``mu_subsample.json``,
``medprobe.json``, ``norm_stats.json`` and ``observed_counts.json``; and ``pool.yaml``, the pool
that uses them. ``predict`` reads the data through ``jepa_mu.mu.reader`` exactly as it reads
``data/``. Everything is seeded, so a regeneration is byte-identical (``test_fixture_regenerates``).

Why 440 samples, not the plan's 200. C3 (``controls.c3_mst``) needs at least 384 distinct
medprobe rows (04 §6.1 P13: three grid sizes 128:128:N), so a 200-sample train split could not
exercise it. Each dataset has 400 train, 20 val and 20 test rows; the train split holds the
first 400 rows, so every index file is sorted. ``mu_subsample.json`` (320 rows) and
``medprobe.json`` (384 rows) are strict subsets of train, drawn as the real preps draw them
(``splits.subset(n_train, k, seed=0)``), with the smaller sizes the fixture's ``pool.yaml``
overrides. Because of those sizes, ``registry.verify`` (whose subset rule uses the real 20,000 /
2,048) is not expected to pass on this fixture; ``predict`` re-hashes every file it opens.

The data are seeded (``default_rng(seed)`` per dataset) and shaped for the pool slug whose
tokenizer and mask the fixture row borrows:

    slug       shape            borrowed tokenizer / mask         what it exercises
    fxtsa      (n, 1, 46)       crop                              ts: p = 2, 23 tokens
    fxtsb      (n, 2, 8)        pendigits                         ts: two channels, aligned spans
    fxtab      x (n, 6), cat    adult                             tab: one-hot tokens, pooled slots
    fxtsalt    (n, 1, 24)       melbournepedestrian               an alternate row
    fxtabalt   x (n, 27)        helena                            tab, numeric only (cat (n, 0))
    fxanchor   (n, 2, 8)        pendigits                         the anchor and both smoke grids
    fxaua      x (n, 64)        higgs (tab) / cifar100 multiblock D13 batch semantics, variable
                                                                  target union, p_tgt not k/64
    fxaub      (n, 2, 8)        pendigits                         c_k < 0 (n_negative_c > 0)
    fxauc      (n, 32, 32) f16  sc35 / sc35 (spec_block)          audio end to end: float16 x,
                                                                  spec tokenizer, spec_block mask

The three ``fxau*`` rows are the ``audio`` primaries (3 x 3 backbones = 9 cells, so θ* is an n = 9
median; the real pool is ts 9 / audio 6 / tab 9, the fixture ts 6 / audio 9 / tab 3). ``fxauc`` is
a real audio row: float16 log-mel-like arrays, as 03 §7 stores audio, read and tokenized as
``sc35`` (N = 1,024). It is the largest dataset (0.9 MB), so the other two audio rows are cheap
stand-ins, each there for one path. A 64-token multiblock mask needs a 64-token tokenizer; the
tabular tokenizer takes its token count from the manifest's own schema, so 64 numeric columns give
64 tokens at N = 64, where an image spec would cost N = 3,072. The three audio rows cannot all be
0.9 MB spectrograms (the fixture stays under 2 MB), and every spec_block mask in ``MASK_SPECS`` has
the same parameters, so three rows sharing one spectrogram dataset would be three copies of one
cell.

The time series are sums of three sinusoids with random amplitude, integer frequency and phase,
plus AR(1) noise and a per-channel offset (so Σ is far from isotropic and uncentred). Tabular
numerics are Gaussian mixed by a fixed matrix with decaying singular values, z-scored on train.
Categorical codes are skewed; one declared level never occurs, as R6's pooled slot allows.
``factor`` data are two sparse, strong latent factors (three coordinates each) plus small
noise: Σ is dominated by rank-one terms tying together coordinates whose tokens have very
different ρ, which drives some c_k = v_kᵀ Σ diag(ρ) v_k below zero (seed chosen so that two do).
Labels alternate 0/1; μ never reads them.

Two calibrated gains (``_calibrate``). μ's data factor r = |c|/a does not change when the data
are rescaled (Σ, a and c all scale by s²), so no choice of data scale moves a product r_k·t_ℓ
onto the threshold. The predictor factor does move: t ∝ 1/g² in the init gain g. So the init-
gain grid gets two settings besides 07 D13's ten, both computed from the anchor row with the
production code, then rounded (12 and 6 significant digits) so that the YAML is byte-stable:

* ``fxpisbnd``: g² ≈ one pair's r_k·t_ℓ(g = 1), refined by Newton on the real t(g) so that the
  pair lands at 1 + 0.3 eps, inside D1's band (1 - eps, 1 + eps] and 3e-7 from both of its
  edges: ``unstable_count_eps_lo`` != ``unstable_count_eps_hi`` (07 D1's boundary audit).
* ``fxpismix``: g² between the 4th and 5th of the eight draws' largest products, so four draws
  have |U| >= 1 and four have |U| = 0: the ``mixed`` class, between -muhi and -mulo (D13 check 3).
"""

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from jepa_mu.data.io import write_npz
from jepa_mu.data.splits import subset, write_index_file
from jepa_mu.utils.hashing import canonical_json, sha256_file

FIXTURE_DIR = Path(__file__).resolve().parent / "mu_fixture"
PREP_VERSION = "fx0000000001"  # a fixed label: the fixture is generated, not prepped
N_TRAIN, N_VAL, N_TEST = 400, 20, 20
MU_SUBSAMPLE_K, MEDPROBE_K = 320, 384  # = the pool.yaml overrides below
SEED = 0  # the subset seed, as in every real prep (03 §5)

# slug -> (kind, shape or (n_numeric, categorical level counts), generator seed)
DATASETS = {
    "fxtsa": ("ts", (1, 46), 1),
    "fxtsb": ("ts", (2, 8), 2),
    "fxtab": ("tab", (6, (3, 4, 2, 5, 3, 2, 4, 3)), 3),
    "fxtsalt": ("ts", (1, 24), 4),
    "fxtabalt": ("tab", (27, ()), 5),
    "fxanchor": ("ts", (2, 8), 6),
    "fxaua": ("tab", (64, ()), 7),
    "fxaub": ("factor", (2, 8), 32),  # seed 32: two c_k < 0, min c/a = -0.17
    "fxauc": ("spec", (32, 32), 9),
}


def _series(rng: np.random.Generator, n: int, channels: int, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    amp = rng.normal(1.0, 0.3, size=(n, channels, 3, 1))
    freq = rng.choice(np.array([1.0, 2.0, 3.0, 5.0]), size=(n, channels, 3, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n, channels, 3, 1))
    x = (amp * np.sin(2.0 * np.pi * freq * t / length + phase)).sum(axis=2)
    noise = rng.normal(0.0, 0.3, size=(n, channels, length))
    for k in range(1, length):  # AR(1), rho = 0.7
        noise[:, :, k] += 0.7 * noise[:, :, k - 1]
    offset = rng.normal(0.0, 1.0, size=(1, channels, 1))
    return (x + noise + offset).astype(np.float32)


def _spectrogram(rng: np.random.Generator, n: int, n_mels: int, n_frames: int) -> np.ndarray:
    mel = np.arange(n_mels, dtype=np.float64)[None, None, :, None]
    frame = np.arange(n_frames, dtype=np.float64)[None, None, None, :]
    shape = (n, 3, 1, 1)  # three time-frequency blobs per sample
    centre_m, centre_f = rng.uniform(0, n_mels, shape), rng.uniform(0, n_frames, shape)
    width_m, width_f = rng.uniform(1.5, 4.0, shape), rng.uniform(2.0, 8.0, shape)
    amp = rng.normal(2.0, 0.5, shape)
    z = ((mel - centre_m) / width_m) ** 2 + ((frame - centre_f) / width_f) ** 2
    blobs = (amp * np.exp(-0.5 * z)).sum(axis=1)
    tilt = -0.05 * np.arange(n_mels, dtype=np.float64)[None, :, None]  # low mels louder
    noise = rng.normal(0.0, 0.2, size=(n, n_mels, n_frames))
    return (blobs + tilt + noise).astype(np.float16)  # audio is stored float16 (03 §7)


def _factors(rng: np.random.Generator, n: int, channels: int, length: int) -> np.ndarray:
    n_coord = channels * length
    load = np.zeros((2, n_coord))
    for j in range(2):
        idx = rng.choice(n_coord, size=3, replace=False)
        load[j, idx] = rng.normal(0.0, 3.0, size=3)
    z = rng.normal(size=(n, 2)) @ load + rng.normal(0.0, 0.05, size=(n, n_coord))
    return z.reshape(n, channels, length).astype(np.float32)


def _tabular(
    rng: np.random.Generator, n: int, n_num: int, levels: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, dict]:
    q, _ = np.linalg.qr(rng.normal(size=(n_num, n_num)))
    mix = q * (0.8 ** np.arange(n_num))[None, :]
    z = rng.normal(size=(n, n_num)) @ mix.T
    mean, std = z[:N_TRAIN].mean(axis=0), z[:N_TRAIN].std(axis=0)
    x = ((z - mean) / std).astype(np.float32)
    cat = np.zeros((n, len(levels)), dtype=np.int64)
    for j, k in enumerate(levels):
        weights = 0.6 ** np.arange(k)
        if j == 1:
            weights[-1] = 0.0  # a declared level that never occurs (pooled slot, 03 R6)
        cat[:, j] = rng.choice(k, size=n, p=weights / weights.sum())
    numeric = [f"num{i}" for i in range(n_num)]
    categorical = [f"cat{j}" for j in range(len(levels))]
    schema = {
        "schema_version": 1,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "levels": {
            c: [f"l{i}" for i in range(k)] for c, k in zip(categorical, levels, strict=True)
        },
        "train_level_counts": {
            c: np.bincount(cat[:N_TRAIN, j], minlength=k).tolist()
            for j, (c, k) in enumerate(zip(categorical, levels, strict=True))
        },
        "n_missing": dict.fromkeys(categorical, 0),
    }
    return x, cat, schema


def _write_dataset(root: Path, slug: str, kind: str, shape: tuple, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_VAL + N_TEST
    extra: dict = {}
    if kind == "ts":
        arrays = {"x": _series(rng, n, *shape)}
    elif kind == "factor":
        arrays = {"x": _factors(rng, n, *shape)}
    elif kind == "spec":
        arrays = {"x": _spectrogram(rng, n, *shape)}
    else:
        x, cat, schema = _tabular(rng, n, *shape)
        arrays = {"x": x, "cat": cat}
        extra["tabular"] = schema
    y = (np.arange(n) % 2).astype(np.int64)
    bounds = {
        "train": (0, N_TRAIN),
        "val": (N_TRAIN, N_TRAIN + N_VAL),
        "test": (N_TRAIN + N_VAL, n),
    }
    out = root / "processed" / slug / PREP_VERSION
    (out / "splits").mkdir(parents=True)
    hist = {}
    for split, (a, b) in bounds.items():
        write_npz(out / f"{split}.npz", **{k: v[a:b] for k, v in arrays.items()}, y=y[a:b])
        write_index_file(out / "splits" / f"{split}.json", np.arange(a, b), seed=SEED)
        labels, counts = np.unique(y[a:b], return_counts=True)
        hist[split] = {str(int(lab)): int(c) for lab, c in zip(labels, counts, strict=True)}
    write_index_file(out / "mu_subsample.json", subset(N_TRAIN, MU_SUBSAMPLE_K, SEED), seed=SEED)
    write_index_file(out / "medprobe.json", subset(N_TRAIN, MEDPROBE_K, SEED), seed=SEED)
    (out / "norm_stats.json").write_text(canonical_json({"synthetic": True}), encoding="utf-8")
    published = {"rows": n, "classes": 2}
    (out / "observed_counts.json").write_text(canonical_json(published), encoding="utf-8")
    manifest = {
        "name": slug,
        "slot": "fixture",
        "source_url": None,
        "loader": "tests/fixtures/make_mu_fixture.py",
        "retrieval_date": "2026-11-18",
        "license_note": "synthetic test fixture",
        "raw_sha256": {},
        "published_counts": published,
        "split_counts": {s: b - a for s, (a, b) in bounds.items()},
        "split_sha256": {
            **{s: sha256_file(out / "splits" / f"{s}.json") for s in bounds},
            "medprobe": sha256_file(out / "medprobe.json"),
            "mu_subsample": sha256_file(out / "mu_subsample.json"),
        },
        "prep_version": PREP_VERSION,
        "processed_sha256": {
            name: sha256_file(out / name)
            for name in ("observed_counts.json", "test.npz", "train.npz", "val.npz")
        },
        "norm_stats_sha256": sha256_file(out / "norm_stats.json"),
        "class_histogram": hist,
        **extra,
    }
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "manifests" / f"{slug}.json").write_text(canonical_json(manifest), encoding="utf-8")


# --------------------------------------------------------------------------- pool.yaml

POOL_HEADER = """\
# The fixture pool for `python -I -m jepa_mu.mu.predict --fixture tests/fixtures/mu_fixture`.
# GENERATED by tests/fixtures/make_mu_fixture.py (see its docstring); do not edit by hand.
#
# It replaces pipeline.yaml's pool, anchor and equal_rows (predict.py, "Readings"); seeds and
# thresholds still come from configs/mu/pipeline.yaml. Every role of the real pool is present,
# and every path P0 can reach: primaries in three domains (ts: 2 datasets x 3 backbones = 6
# cells, an even median; tab: 1 x 3 = 3, an odd median that IS a cell's value, so `>=` vs `>`
# matters; audio: 3 x 3 = 9, an odd n = 9 median. The real pool is ts 9 / audio 6 / tab 9, this
# fixture ts 6 / audio 9 / tab 3), an alternate per ts/tab, the anchor (upstream_sorted_*), a
# 2-setting mask-ratio grid with its replicate, and the init-gain grid: 07 D13's ten gains plus
# two calibrated ones (fxpisbnd: a pair just above the threshold, inside the eps band;
# fxpismix: the mixed class).
# All four mask kinds run: ts_span, tab_subset, spec_block (fxauc) and multiblock (fxaua).
#
# Fixture rows borrow a real slug's tokenizer and mask (`tokenizer:` / `mask:`); the real pool
# may not. The mask grid's two settings borrow two different 16-token masks (twopatterns: one
# 16-step channel; pendigits: two time-aligned 8-step channels), so lo and hi really differ.
fixture:
  overrides:
    n_init_draws: 8         # the real 64 (07 D6) would make each fixture run take ~30 s
    mu_subsample_cap: 320   # < n_train = 400, so mu_subsample.json is a strict subset
    medprobe_size: 384      # < n_train; the fewest rows C3 accepts (04 §6.1 P13)
  anchor: fxanchor
  equal_rows:
    - [fxctx85, fxanchor]
    - [fxpis0002, fxanchor]
  pool:
"""
B3 = ("b1", "b2", "b3")


def _row(slug: str, role: str, domain: str, tokenizer: str, mask: str, **extra: object) -> dict:
    smoke = role == "smoke"  # 07 D13: one backbone, the anchor's data
    return {
        "slug": slug,
        "role": role,
        "domain": domain,
        "backbones": ("b1",) if smoke else B3,
        **({"data": "fxanchor"} if smoke else {}),
        "tokenizer": tokenizer,
        "mask": mask,
        **extra,
    }


def _gain_row(suffix: str, gain: float) -> dict:
    return _row(f"fxpis{suffix}", "smoke", "anchor", "pendigits", "pendigits", grid="gain",
                key=f"fx_pis{suffix}", gain=gain, nominal_std=float(f"{0.02 * gain:.12g}"))  # fmt: skip


POOL_ROWS = (
    _row("fxtsa", "primary", "ts", "crop", "crop"),
    _row("fxtsb", "primary", "ts", "pendigits", "pendigits"),
    _row("fxtab", "primary", "tab", "adult", "adult"),
    _row("fxaua", "primary", "audio", "higgs", "cifar100"),  # multiblock
    _row("fxaub", "primary", "audio", "pendigits", "pendigits"),  # c_k < 0
    _row("fxauc", "primary", "audio", "sc35", "sc35"),  # float16, spec, spec_block
    _row("fxanchor", "anchor", "anchor", "pendigits", "pendigits"),
    _row("fxtsalt", "alternate", "ts", "melbournepedestrian", "melbournepedestrian"),
    _row("fxtabalt", "alternate", "tab", "helena", "helena"),
    _row("fxctx30", "smoke", "anchor", "pendigits", "twopatterns", grid="mask", key="fx_c030",
         context_ratio=0.3),
    _row("fxctx85", "smoke", "anchor", "pendigits", "pendigits", grid="mask", key="fx_c085",
         context_ratio=0.85),
)  # fmt: skip
D13_GAINS = (  # 07 D13's ten settings: (slug suffix = 1000 x nominal std, gain)
    ("0002", 1.0), ("0005", 2.5), ("0010", 5.0), ("0020", 10.0), ("0050", 25.0),
    ("0080", 40.0), ("0100", 50.0), ("0200", 100.0), ("0500", 250.0), ("1000", 500.0),
)  # fmt: skip


def _flow(row: dict) -> str:
    """One pool row as a YAML flow mapping; floats by ``repr``, which reads back exactly."""

    def value(v: object) -> str:
        return (
            f"[{', '.join(v)}]"
            if isinstance(v, tuple)
            else repr(v)
            if isinstance(v, float)
            else str(v)
        )

    return "{" + ", ".join(f"{k}: {value(v)}" for k, v in row.items()) + "}"


def _write_pool(root: Path, calibrated: dict[str, float]) -> None:
    rows = [*POOL_ROWS, *(_gain_row(*g) for g in D13_GAINS)]
    rows += [_gain_row(k, g) for k, g in sorted(calibrated.items())]
    text = POOL_HEADER + "".join(f"    - {_flow(row)}\n" for row in rows)
    (root / "pool.yaml").write_text(text, encoding="utf-8")


def _calibrate(root: Path) -> dict[str, float]:
    """The two calibrated gains (module docstring), from the anchor row's production μ."""
    # Imported here: predict pins BLAS threads on import, which only the calibration needs.
    from jepa_mu.models.recipes import load_recipe
    from jepa_mu.mu import aggregate, predict

    with threadpool_limits(limits=1):  # the pipeline's own setting (bit-stable eigh)
        cfg = predict.load_config(root)
        anchor = next(r for r in cfg.pool if r.slug == cfg.anchor)
        recipes = {b: load_recipe(b, cfg.backbone_root) for b in anchor.backbones}
        res = predict.compute_row(anchor, cfg, root, recipes)
        ps, _ = res.cells[f"{anchor.slug}__b1"]
        r = np.asarray(res.ds.r)

        def products(gain: float) -> np.ndarray:  # (draw, k, l), NaN where t is excluded
            t = predict._pred(recipes["b1"], ps.p_tgt, gain, cfg).t
            return r[None, :, None] * t[:, None, :]

        p1 = products(1.0)
        top = np.sort(np.nanmax(p1, axis=(1, 2)))  # each draw's largest product at g = 1
        # D13's g = 5 is then positive and g = 10 zero, so fxpismix is the only setting between
        if not (top[0] > 25.0 and top[-1] < 100.0 and top[4] / top[3] > 1.001):
            raise RuntimeError(f"anchor products {top} no longer fit between g = 5 and g = 10")
        g_mix = float(f"{(top[3] * top[4]) ** 0.25:.6g}")
        # fxpisbnd: one pair at 1 + 0.3 eps, inside (1, 1 + eps]: unstable_count and _eps_lo
        # count it, _eps_hi does not, and it sits 3e-7 from both edges, far beyond the ~1e-12
        # that rounding g to 12 digits moves it.
        target = 1.0 + 0.3 * aggregate.EPS
        finite = p1[np.isfinite(p1)]
        g = math.sqrt(float(finite[np.argmin(np.abs(np.log(finite / 3.0)))]))
        for _ in range(3):  # Newton on t ∝ 1/g², with the real t(g) each step
            pg = products(g)
            g *= math.sqrt(float(pg.flat[np.nanargmin(np.abs(pg - target))]) / target)
        g_bnd = float(f"{g:.12g}")
        gap = float(np.nanmin(np.abs(products(g_bnd) - target)))
        if not (gap < 1e-9 and 1.0 < g_bnd < 2.5 and g_bnd**2 < top[0]):  # and still positive
            raise RuntimeError(f"boundary gain {g_bnd}: gap {gap}, products {top}")
    return {"bnd": g_bnd, "mix": g_mix}


def generate(root: Path) -> None:
    """(Re)write ``root/manifests``, ``root/processed`` and ``root/pool.yaml``."""
    root = Path(root)
    for sub in ("manifests", "processed"):
        if (root / sub).exists():
            shutil.rmtree(root / sub)
    for slug, (kind, shape, seed) in DATASETS.items():
        _write_dataset(root, slug, kind, shape, seed)
    _write_pool(root, {})  # the pool without the calibrated settings, to calibrate them on
    _write_pool(root, _calibrate(root))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=FIXTURE_DIR)
    generate(ap.parse_args().out)
