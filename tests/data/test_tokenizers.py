"""Tokenizer tests: geometry per pool row (03 §1b.4), layout pins, the R6 one-hot rule, purity."""

import hashlib

import numpy as np
import pytest

from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.data.tokenizers import (
    TAB_SLUGS,
    TOKENIZER_SPECS,
    TokenizerSpec,
    coord_token_index,
    detokenize,
    flatten,
    spec_for,
    tokenize,
)

# 03 §1b.2: the 37 pool slugs. The tabular five get their spec from the manifest (spec_for).
POOL = [
    "forda", "elecdev", "pendigits", "sc35", "audiomnist", "adult", "helena", "jannis",
    "cifar100", "starlightcurves", "wafer", "twopatterns", "crop", "melbournepedestrian",
    "spokenarabicdigits", "sc35b", "sc35c", "sc11", "higgs", "aloi",
    *(f"cifar100ctx{k}" for k in ("20", "30", "40", "50", "60", "70", "85")),
    *(f"cifar100pis{k}" for k in ("0002", "0005", "0010", "0020", "0050", "0080", "0100",
                                  "0200", "0500", "1000")),
]  # fmt: skip
SMOKE = [s for s in POOL if s.startswith(("cifar100ctx", "cifar100pis"))]

# 03 §1b.4, copied from the table: slug -> (kind, T, width per token, N).
GEOMETRY = {
    "forda": ("ts", 31, 16, 496),
    "elecdev": ("ts", 12, 8, 96),
    "pendigits": ("ts", 16, 1, 16),
    "starlightcurves": ("ts", 64, 16, 1024),
    "wafer": ("ts", 19, 8, 152),
    "twopatterns": ("ts", 16, 8, 128),
    "crop": ("ts", 23, 2, 46),
    "melbournepedestrian": ("ts", 12, 2, 24),
    "spokenarabicdigits": ("ts", 299, 4, 1196),
    **{s: ("spec", 64, 16, 1024) for s in ("sc35", "sc35b", "sc35c", "sc11", "audiomnist")},
    **{s: ("img", 64, 48, 3072) for s in ("cifar100", *SMOKE)},
}

# 03 §1b.3: channels x length of each TS row's processed array (SpokenArabicDigits: L = 93, R4b).
TS_SHAPE = {
    "forda": (1, 500), "elecdev": (1, 96), "pendigits": (2, 8), "starlightcurves": (1, 1024),
    "wafer": (1, 152), "twopatterns": (1, 128), "crop": (1, 46), "melbournepedestrian": (1, 24),
    "spokenarabicdigits": (13, 93),
}  # fmt: skip


def _input(slug: str, n: int = 3, dtype=np.float32) -> np.ndarray:
    """A processed-array-shaped input whose every value is distinct (its flat position)."""
    kind = GEOMETRY[slug][0]
    shape = {"ts": TS_SHAPE.get(slug), "spec": (32, 32), "img": (3, 32, 32)}[kind]
    return np.arange(n * int(np.prod(shape)), dtype=np.float64).reshape(n, *shape).astype(dtype)


def _tab_manifest(n_numeric: int, cat_counts: dict[str, list[int]]) -> dict:
    """A ``manifest`` with a schema-v1 ``tabular`` object (tabular.py docstring), fixture data."""
    return {
        "tabular": {
            "schema_version": 1,
            "numeric_columns": [f"num{i}" for i in range(n_numeric)],
            "categorical_columns": list(cat_counts),
            "levels": {c: [f"{c}_l{k}" for k in range(len(v))] for c, v in cat_counts.items()},
            "train_level_counts": cat_counts,
        }
    }


# Fixture manifests with 03 §1b.3's feature counts. Adult: the declared levels of 03 §1b.4 (with
# __missing__ for workclass, occupation, native-country), every one seen in train.
ADULT_DECLARED = {"workclass": 9, "education": 16, "marital-status": 7, "occupation": 15,
                  "relationship": 6, "race": 5, "sex": 2, "native-country": 42}  # fmt: skip
TAB_MANIFESTS = {
    "adult": _tab_manifest(6, {c: [10] * k for c, k in ADULT_DECLARED.items()}),
    **{s: _tab_manifest(f, {}) for s, f in (("helena", 27), ("jannis", 54), ("higgs", 28),
                                            ("aloi", 128))},
}  # fmt: skip


def _onehot_slots(tokens, spec: TokenizerSpec) -> np.ndarray:
    """(n, Fc) the hot slot of each categorical token; asserts exactly one hot coordinate."""
    fn = len(dict(spec.params)["numeric_columns"])
    cat = tokens.values[:, fn:, :]
    assert np.all(cat.sum(axis=2) == 1)
    return cat.argmax(axis=2)


# ------------------------------------------------------------------ geometry


def test_specs_cover_every_pool_row():
    assert set(TOKENIZER_SPECS) | set(TAB_SLUGS) == set(POOL)
    assert not set(TOKENIZER_SPECS) & set(TAB_SLUGS)
    assert set(TAB_SLUGS) == {"adult", "helena", "jannis", "higgs", "aloi"}
    assert all(spec.name == slug for slug, spec in TOKENIZER_SPECS.items())


@pytest.mark.parametrize("slug", sorted(GEOMETRY))
def test_token_geometry(slug):
    kind, n_tokens, width, n_coords = GEOMETRY[slug]
    spec = TOKENIZER_SPECS[slug]
    assert spec.kind == kind
    assert spec.n_tokens == n_tokens
    assert spec.width == (width,) * n_tokens
    assert sum(spec.width) == n_coords
    tokens = tokenize(spec, _input(slug))
    assert tokens.values.shape == (3, n_tokens, width)
    assert tokens.width.dtype == np.int64
    assert tokens.width.tolist() == list(spec.width)
    assert flatten(tokens).shape == (3, n_coords)


@pytest.mark.parametrize("slug", SMOKE + ["sc35b", "sc35c", "sc11"])
def test_variant_rows_share_their_base_tokenizer(slug):
    """Smoke rows use the anchor's image tokenizer; SC variants share sc35's (03 §1b.2, §1b.4)."""
    base = TOKENIZER_SPECS["cifar100" if slug in SMOKE else "sc35"]
    spec = TOKENIZER_SPECS[slug]
    assert (spec.kind, spec.n_tokens, spec.width, spec.params) == (
        base.kind, base.n_tokens, base.width, base.params
    )  # fmt: skip


@pytest.mark.parametrize(
    ("slug", "n_numeric"), [("helena", 27), ("jannis", 54), ("higgs", 28), ("aloi", 128)]
)
def test_numeric_only_tab_geometry(slug, n_numeric):
    spec = spec_for(slug, TAB_MANIFESTS[slug])
    assert (spec.name, spec.kind, spec.n_tokens) == (slug, "tab", n_numeric)
    assert spec.width == (1,) * n_numeric


def test_adult_declared_levels_give_n_88():
    """03 §1b.4: Adult's declared levels (all seen in train) give widths summing to 82, N = 88."""
    spec = spec_for("adult", TAB_MANIFESTS["adult"])
    assert spec.n_tokens == 14
    assert spec.width == (1,) * 6 + (10, 16, 8, 16, 7, 6, 3, 16)
    assert sum(spec.width) == 88


MASK_KIND = {"ts": "ts_span", "spec": "spec_block", "img": "multiblock", "tab": "tab_subset"}


def test_mask_tokenizer_n_tokens_agree():
    """masks.py copies T from 03 §1b.4 without importing this module; both must agree, and on
    the token geometry too (PenDigits 8 steps × 2 channels and 16 × 1 have the same T)."""
    assert set(MASK_SPECS) == set(TOKENIZER_SPECS) | set(TAB_SLUGS)
    for slug, spec in TOKENIZER_SPECS.items():
        mask, tok = MASK_SPECS[slug], dict(spec.params)
        m = dict(mask.params)
        assert (mask.kind, mask.n_tokens) == (MASK_KIND[spec.kind], spec.n_tokens), slug
        if spec.kind == "ts":
            assert (m["channels"], m["steps"]) == (tok["channels"], tok["steps"]), slug
        else:  # the mask's token grid is the tokenizer's 32/4 × 32/4 patch grid
            rows, cols = (tok["n_mels"], tok["n_frames"]) if spec.kind == "spec" else (
                tok["height"], tok["width"])  # fmt: skip
            assert (
                (m["height"], m["width"]) == (8, 8) == (rows // tok["patch"], cols // tok["patch"])
            )
    for slug in TAB_SLUGS:
        spec = spec_for(slug, TAB_MANIFESTS[slug])
        assert (MASK_SPECS[slug].kind, MASK_SPECS[slug].n_tokens) == ("tab_subset", spec.n_tokens)


# ------------------------------------------------------------------ layout pins


def test_forda_drops_trailing_4():
    spec = TOKENIZER_SPECS["forda"]
    x = _input("forda")
    tokens = tokenize(spec, x)
    for t in range(31):
        assert np.array_equal(tokens.values[0, t], x[0, 0, 16 * t : 16 * t + 16])
    y = x.copy()
    y[:, :, 496:] = -1.0  # the dropped tail never reaches a token
    assert np.array_equal(tokenize(spec, y).values, tokens.values)


def test_pendigits_token_order():
    """Token 8·c + t is channel c's timestep t (patch length 1)."""
    x = _input("pendigits")
    tokens = tokenize(TOKENIZER_SPECS["pendigits"], x)
    for c in range(2):
        for t in range(8):
            assert np.array_equal(tokens.values[:, 8 * c + t, 0], x[:, c, t])


def test_spokenarabicdigits_token_order():
    """R4b: token 23·c + t is channel c's patch t (p = 4); sample 92, the 93rd, is dropped."""
    x = _input("spokenarabicdigits")
    tokens = tokenize(TOKENIZER_SPECS["spokenarabicdigits"], x)
    for c in range(13):
        for t in range(23):
            assert np.array_equal(tokens.values[:, 23 * c + t], x[:, c, 4 * t : 4 * t + 4])
    assert not np.isin(x[:, :, 92], tokens.values).any()


def test_spec_patch_layout():
    """Token 8·i_mel + j_frame; patch coordinate 4·a + b is (mel 4i + a, frame 4j + b)."""
    x = _input("sc35")
    tokens = tokenize(TOKENIZER_SPECS["sc35"], x)
    for i in range(8):
        for j in range(8):
            for a in range(4):
                for b in range(4):
                    got = tokens.values[:, 8 * i + j, 4 * a + b]
                    assert np.array_equal(got, x[:, 4 * i + a, 4 * j + b])


def test_img_patch_layout():
    """Token 8·i + j; patch coordinate 12·r + 3·s + c is (channel c, row 4i + r, col 4j + s)."""
    x = _input("cifar100")
    tokens = tokenize(TOKENIZER_SPECS["cifar100"], x)
    for i in range(8):
        for j in range(8):
            for r in range(4):
                for s in range(4):
                    for c in range(3):
                        got = tokens.values[:, 8 * i + j, 12 * r + 3 * s + c]
                        assert np.array_equal(got, x[:, c, 4 * i + r, 4 * j + s])


# ------------------------------------------------------------------ tabular (R6)


def test_tab_onehot_cap():
    """20 train levels -> width 16 (15 own slots + pooled 15); 3 levels -> width 4."""
    # c20: codes 0..19 seen in train, more frequent at higher code; code 20 declared, unseen.
    c20 = [k + 1 for k in range(20)] + [0]
    spec = spec_for("adult", _tab_manifest(1, {"c20": c20, "c3": [5, 9, 1]}))
    assert spec.width == (1, 16, 4)
    codes20 = np.arange(21)
    codes3 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    num = np.zeros((21, 1), dtype=np.float32)
    slots = _onehot_slots(tokenize(spec, (num, np.stack([codes20, codes3], axis=1))), spec)
    # count-descending: code 19 -> slot 0, ..., code 5 -> slot 14; codes 0..4 and unseen 20 -> 15
    assert slots[:, 0].tolist() == [15] * 5 + list(range(14, -1, -1)) + [15]
    assert slots[:, 1].tolist() == [1, 0, 2] * 7  # counts 5, 9, 1; slot 3 empty
    assert not (slots[:, 1] == 3).any()


def test_tab_ties_broken_by_code():
    spec = spec_for("adult", _tab_manifest(0, {"a": [5, 7, 5, 7, 0], "b": [1] * 17}))
    assert spec.width == (5, 16)
    cat = np.stack([np.arange(17) % 5, np.arange(17)], axis=1)
    slots = _onehot_slots(tokenize(spec, (np.zeros((17, 0), np.float32), cat)), spec)
    assert slots[:5, 0].tolist() == [2, 0, 3, 1, 4]  # 7s first (codes 1, 3), then 5s, unseen -> 4
    assert slots[:, 1].tolist() == list(range(15)) + [15, 15]  # tie at the cap: lowest codes keep


def test_tab_train_absent_level_is_not_a_level():
    """A declared level with train count 0 does not count toward n_levels_train (03 R6)."""
    spec = spec_for("adult", _tab_manifest(0, {"a": [4, 0, 2]}))
    assert spec.width == (3,)
    slots = _onehot_slots(tokenize(spec, (np.zeros((3, 0)), np.array([[0], [1], [2]]))), spec)
    assert slots[:, 0].tolist() == [0, 2, 1]


def test_tab_token_order_numeric_then_categorical():
    spec = spec_for("adult", _tab_manifest(2, {"a": [3, 1], "b": [1, 1, 1]}))
    assert spec.width == (1, 1, 3, 4)
    num = np.array([[0.5, -1.25], [2.0, 3.0]], dtype=np.float32)
    cat = np.array([[0, 2], [1, 0]])
    tokens = tokenize(spec, (num, cat))
    assert tokens.values.dtype == np.float32
    assert tokens.values.shape == (2, 4, 4)
    want = np.zeros((2, 4, 4), dtype=np.float32)
    want[:, 0, 0], want[:, 1, 0] = num[:, 0], num[:, 1]
    want[0, 2, 0], want[1, 2, 1] = 1, 1  # a: code 0 -> slot 0, code 1 -> slot 1
    want[0, 3, 2], want[1, 3, 0] = 1, 1  # b: code 2 -> slot 2, code 0 -> slot 0
    assert np.array_equal(tokens.values, want)  # zero beyond each token's width
    assert flatten(tokens).tolist() == [
        [0.5, -1.25, 1, 0, 0, 0, 0, 1, 0],
        [2, 3, 0, 1, 0, 1, 0, 0, 0],
    ]


@pytest.mark.parametrize("bad", [-1, 2])
def test_tab_rejects_out_of_range_code(bad):
    spec = spec_for("adult", _tab_manifest(0, {"a": [3, 1]}))
    with pytest.raises(ValueError, match="code"):
        tokenize(spec, (np.zeros((1, 0), np.float32), np.array([[bad]])))


def test_tab_rejects_float_codes():
    spec = spec_for("adult", _tab_manifest(0, {"a": [3, 1]}))
    with pytest.raises(ValueError, match="integer"):
        tokenize(spec, (np.zeros((1, 0), np.float32), np.array([[0.0]])))


def test_spec_for_rejects_bad_manifest():
    manifest = _tab_manifest(1, {"a": [3, 1]})
    manifest["tabular"]["schema_version"] = 2
    with pytest.raises(ValueError, match="schema"):
        spec_for("adult", manifest)
    manifest = _tab_manifest(1, {"a": [3, 1]})
    manifest["tabular"]["levels"]["a"].append("extra")
    with pytest.raises(ValueError, match="levels"):
        spec_for("adult", manifest)


def test_spec_for_non_tab_and_unknown_slugs():
    assert spec_for("forda", {}) is TOKENIZER_SPECS["forda"]
    with pytest.raises(KeyError):
        spec_for("mnist", _tab_manifest(1, {}))


# ------------------------------------------------------------------ inverse, flatten, purity


@pytest.mark.parametrize("slug", sorted(GEOMETRY))
def test_roundtrip_coverage(slug):
    """detokenize ∘ tokenize is the identity on the covered span (TS: the first p·T samples)."""
    spec = TOKENIZER_SPECS[slug]
    x = _input(slug)
    tokens = tokenize(spec, x)
    back = detokenize(spec, tokens)
    assert not np.shares_memory(back, tokens.values)
    if spec.kind == "ts":
        p = dict(spec.params)
        covered = p["patch"] * p["steps"]
        assert back.shape == (*x.shape[:2], covered)
        assert np.array_equal(back, x[:, :, :covered])
    else:
        assert np.array_equal(back, x)
    assert back.dtype == x.dtype


def test_detokenize_rejects_tab():
    spec = spec_for("adult", _tab_manifest(1, {"a": [3, 1]}))
    tokens = tokenize(spec, (np.zeros((1, 1), np.float32), np.array([[0]])))
    with pytest.raises(ValueError, match="tab"):
        detokenize(spec, tokens)


def _flatten_cases():
    tab = spec_for("adult", _tab_manifest(2, {"a": [3, 1], "b": [1] * 20, "c": [2, 2, 2]}))
    cat = np.array([[0, 7, 1], [1, 19, 2], [0, 0, 0]])
    tab_x = (np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32), cat)
    slugs = ("forda", "spokenarabicdigits", "sc35", "cifar100")
    cases = [pytest.param(TOKENIZER_SPECS[s], _input(s), id=s) for s in slugs]
    return [*cases, pytest.param(tab, tab_x, id="tab")]


@pytest.mark.parametrize(("spec", "x"), _flatten_cases())
def test_flatten_matches_coord_index(spec, x):
    tokens = tokenize(spec, x)
    idx = coord_token_index(spec)
    flat = flatten(tokens)
    assert idx.dtype == np.int64
    assert idx.shape == (sum(spec.width),)
    assert np.array_equal(idx, np.repeat(np.arange(spec.n_tokens), spec.width))
    assert flat.shape == (tokens.values.shape[0], sum(spec.width))
    assert flat.dtype == np.float64
    for t in range(spec.n_tokens):
        assert np.array_equal(flat[:, idx == t], tokens.values[:, t, : spec.width[t]])


@pytest.mark.parametrize(("spec", "x"), _flatten_cases())
def test_tokenize_pure(spec, x):
    """Two calls give identical bytes; the input is neither modified nor aliased."""
    parts = x if isinstance(x, tuple) else (x,)
    before = [p.tobytes() for p in parts]
    a, b = tokenize(spec, x), tokenize(spec, x)
    assert a.values.tobytes() == b.values.tobytes()
    assert np.array_equal(a.width, b.width)
    assert [p.tobytes() for p in parts] == before
    assert not any(np.shares_memory(a.values, p) for p in parts)
    assert flatten(a).tobytes() == flatten(b).tobytes()


@pytest.mark.parametrize(
    ("spec", "x"),
    [*_flatten_cases(), pytest.param(TOKENIZER_SPECS["sc35"], _input("sc35", dtype=np.float16),
                                     id="sc35-float16")],
)  # fmt: skip
def test_flatten_is_c_contiguous_float64(spec, x):
    """07 §7.1 step 1 asserts float64 and C order on x; the mu subsample is also sha256-hashed."""
    flat = flatten(tokenize(spec, x))
    assert flat.dtype == np.float64
    assert flat.flags.c_contiguous
    hashlib.sha256(flat)  # raises on a non-C-contiguous buffer


# Literal (flat coordinate, source index) pairs, written out by hand from the layout pins, so the
# expected values are not re-derived with the implementation's reshapes. x[0] holds its own flat
# positions, so equality identifies the exact source sample.
LITERAL_COORDS = {
    # img: coordinate 48·(8i + j) + 12r + 3s + c = x[0, c, 4i + r, 4j + s]
    "cifar100": [(0, (0, 0, 0)), (1, (1, 0, 0)), (2, (2, 0, 0)), (3, (0, 0, 1)), (12, (0, 1, 0)),
                 (47, (2, 3, 3)), (48, (0, 0, 4)), (384, (0, 4, 0)), (1049, (2, 11, 21)),
                 (3071, (2, 31, 31))],
    # spec: coordinate 16·(8i + j) + 4a + b = x[0, 4i + a (mel), 4j + b (frame)]
    "sc35": [(0, (0, 0)), (1, (0, 1)), (4, (1, 0)), (15, (3, 3)), (16, (0, 4)), (128, (4, 0)),
             (349, (11, 21)), (1023, (31, 31))],
    # PenDigits: coordinate 8·c + t = x[0, c, t]
    "pendigits": [(0, (0, 0)), (7, (0, 7)), (8, (1, 0)), (15, (1, 7))],
    # SpokenArabicDigits: coordinate 92·c + k = x[0, c, k] (92 kept samples per channel)
    "spokenarabicdigits": [(0, (0, 0)), (91, (0, 91)), (92, (1, 0)), (1195, (12, 91))],
    # FordA: coordinate k = x[0, 0, k] for the 496 kept samples
    "forda": [(0, (0, 0)), (16, (0, 16)), (495, (0, 495))],
}  # fmt: skip


@pytest.mark.parametrize("slug", sorted(LITERAL_COORDS))
def test_flatten_literal_coordinates(slug):
    x = _input(slug)
    flat = flatten(tokenize(TOKENIZER_SPECS[slug], x))
    for coord, src in LITERAL_COORDS[slug]:
        assert flat[0, coord] == x[(0, *src)], (coord, src)


def test_coord_token_index_literal():
    assert coord_token_index(TOKENIZER_SPECS["cifar100"])[[0, 47, 48, 1049, 3071]].tolist() == [
        0, 0, 1, 21, 63]  # fmt: skip
    assert coord_token_index(TOKENIZER_SPECS["pendigits"]).tolist() == list(range(16))
    assert coord_token_index(TOKENIZER_SPECS["forda"])[[0, 15, 16, 495]].tolist() == [0, 0, 1, 30]
    tab = spec_for("adult", _tab_manifest(2, {"a": [3, 1], "b": [1, 1, 1]}))  # widths 1, 1, 3, 4
    assert coord_token_index(tab).tolist() == [0, 1, 2, 2, 2, 3, 3, 3, 3]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_tokenize_keeps_input_dtype(dtype):
    tokens = tokenize(TOKENIZER_SPECS["sc35"], _input("sc35", dtype=dtype))
    assert tokens.values.dtype == dtype


@pytest.mark.parametrize(
    ("slug", "shape"),
    [("forda", (2, 1, 496)), ("forda", (2, 2, 500)), ("forda", (1, 500)), ("sc35", (2, 32, 31)),
     ("cifar100", (2, 32, 32, 3))],
)  # fmt: skip
def test_tokenize_rejects_wrong_shape(slug, shape):
    with pytest.raises(ValueError, match="shape"):
        tokenize(TOKENIZER_SPECS[slug], np.zeros(shape, dtype=np.float32))
