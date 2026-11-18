"""Task 7: UCR/UEA time-series loaders (03 §1b, §2.1, §3.1).

No network: raw data are tiny synthetic ``.ts`` files laid out the way aeon stores them
(``<raw>/<Name>/<Name>_TRAIN.ts``), plus ``tests/fixtures/tiny.ts``. The one real download is
``test_pendigits_real_fetch`` (``-m network``).
"""

import functools
import hashlib
import http.client
import io
import json
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from jepa_mu.data import registry, ts_common, ucr, uea
from jepa_mu.data.download import DownloadError
from jepa_mu.data.registry import (
    DatasetEntry,
    IntegrityError,
    build_processed,
    ensure_raw,
    load_split,
    read_manifest,
    rebuild_check,
    verify,
)
from jepa_mu.data.ts_common import TsSpec, label_map, prepare_ts, znorm
from jepa_mu.utils.hashing import canonical_json

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

# 03 §1b.3 (published counts) and §1b.2 (roles), transcribed independently of the loaders.
POOL = {
    "forda": ("primary", "FordA", (3601, 1320, 500, 1, 2)),
    "elecdev": ("primary", "ElectricDevices", (8926, 7711, 96, 1, 7)),
    "pendigits": ("primary", "PenDigits", (7494, 3498, 8, 2, 10)),
    "starlightcurves": ("alternate", "StarLightCurves", (1000, 8236, 1024, 1, 3)),
    "wafer": ("alternate", "Wafer", (1000, 6164, 152, 1, 2)),
    "twopatterns": ("alternate", "TwoPatterns", (1000, 4000, 128, 1, 4)),
    "crop": ("alternate", "Crop", (7200, 16800, 46, 1, 24)),
    "melbournepedestrian": ("alternate", "MelbournePedestrian", (1194, 2439, 24, 1, 10)),
    "spokenarabicdigits": ("alternate", "SpokenArabicDigits", (6599, 2199, 93, 13, 10)),
}
# 03 §1b.3 "Our train / val / test"
OUR_SPLITS = {
    "forda": (3241, 360, 1320),
    "elecdev": (8033, 893, 7711),
    "pendigits": (6745, 749, 3498),
    "starlightcurves": (900, 100, 8236),
    "wafer": (900, 100, 6164),
    "twopatterns": (900, 100, 4000),
    "crop": (6480, 720, 16800),
    "melbournepedestrian": (1075, 119, 2439),
    "spokenarabicdigits": (5939, 660, 2199),
}


# ------------------------------------------------------------------ synthetic .ts files


def write_ts(root: Path, name: str, split: str, series: list[np.ndarray], labels: list[str]):
    """Write ``<root>/<name>/<name>_<SPLIT>.ts`` from (c, L_i) float64 arrays (NaN allowed)."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    lengths = {s.shape[1] for s in series}
    classes = sorted(set(labels))
    head = [
        f"@problemName {name}",
        "@timestamps false",
        f"@missing {str(any(np.isnan(s).any() for s in series)).lower()}",
        f"@univariate {str(series[0].shape[0] == 1).lower()}",
        f"@dimensions {series[0].shape[0]}",
        f"@equalLength {str(len(lengths) == 1).lower()}",
        f"@seriesLength {max(lengths)}",
        "@classLabel true " + " ".join(classes),
        "@data",
    ]
    rows = [
        ":".join(",".join("NaN" if np.isnan(v) else repr(float(v)) for v in ch) for ch in s)
        + f":{lab}"
        for s, lab in zip(series, labels, strict=True)
    ]
    (d / f"{name}_{split.upper()}.ts").write_text("\n".join([*head, *rows]) + "\n")


def synth(root, name, n_train, n_test, c=2, length=12, labels=("1", "10", "2"), seed=0):
    """Random equal-length dataset; returns the (train, test) series for later comparison."""
    rng = np.random.default_rng(seed)
    out = {}
    for split, n in (("train", n_train), ("test", n_test)):
        series = [rng.normal(size=(c, length)) * rng.uniform(0.5, 3) + 7 for _ in range(n)]
        labs = [labels[i % len(labels)] for i in range(n)]
        write_ts(root, name, split, series, labs)
        out[split] = (series, labs)
    return out


def spec_for(n_train, n_test, length, channels, classes, **kw) -> TsSpec:
    counts = {
        "train": n_train, "test": n_test, "length": length, "channels": channels,
        "classes": classes,
    }  # fmt: skip
    return TsSpec(slug="tinyts", aeon_name="Tiny", published_counts=counts, **kw)


def run_prep(raw: Path, tmp_path: Path, spec: TsSpec) -> Path:
    out = tmp_path / "out"
    out.mkdir(parents=True)
    prepare_ts(raw, out, spec)
    return out


def load(out: Path, split: str):
    with np.load(out / f"{split}.npz", allow_pickle=False) as z:
        return z["x"], z["y"]


# ------------------------------------------------------------------ pure functions


def test_znorm_ddof0():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 3, 40)) * rng.uniform(0.5, 4, size=(5, 3, 1)) + 11.0
    z = znorm(x)
    np.testing.assert_allclose(z.mean(axis=-1), 0.0, atol=1e-6)
    np.testing.assert_allclose(z.std(axis=-1, ddof=0), 1.0, atol=1e-6)
    # ddof = 1 would give std sqrt((L-1)/L) != 1: the test would catch the wrong convention.
    assert abs(z.std(axis=-1, ddof=1).mean() - 1.0) > 1e-3


def test_znorm_is_per_series_and_per_channel():
    x = np.stack([np.arange(10.0), 100 * np.arange(10.0)])[None]  # 1 series, 2 channels
    z = znorm(x)
    np.testing.assert_allclose(z[0, 0], z[0, 1])  # scale and offset of each channel vanish


def test_znorm_epsilon_is_added_to_std():
    """03 §3.1 gives eps = 1e-8 without a placement; the pinned reading is (x - mean)/(std + eps)."""
    x = np.array([[[0.0, 2e-8]]])  # mean 1e-8, std 1e-8
    np.testing.assert_allclose(znorm(x)[0, 0], [-0.5, 0.5], rtol=1e-12)


@pytest.mark.parametrize("value", [0.0, 3.3, -1e7, 0.1])
def test_znorm_constant_series_is_exactly_zero(value):
    z = znorm(np.full((2, 1, 17), value))
    assert (z == 0).all()


def test_znorm_is_idempotent_on_normalized_data():
    x = np.random.default_rng(3).normal(size=(4, 2, 30))
    np.testing.assert_allclose(znorm(znorm(x)), znorm(x), atol=1e-7)


def test_label_map_numeric_sort():
    assert label_map(["1", "10", "2"]) == {"1": 0, "2": 1, "10": 2}
    assert label_map(np.array(["10", "2", "1", "2"])) == {"1": 0, "2": 1, "10": 2}


def test_label_map_numeric_with_negatives_and_decimals():
    assert label_map(["-1", "1", "0.5", "-10"]) == {"-10": 0, "-1": 1, "0.5": 2, "1": 3}


def test_label_map_lexicographic_when_any_label_is_not_a_number():
    assert label_map(["b", "a", "10"]) == {"10": 0, "a": 1, "b": 2}
    # "nan" and "inf" parse as floats but are not numbers a label order can rest on
    assert label_map(["2", "nan", "10"]) == {"10": 0, "2": 1, "nan": 2}
    assert label_map(["inf", "3"]) == {"3": 0, "inf": 1}


def test_label_map_is_dense_and_deterministic_whatever_the_input_order():
    a = label_map(["3", "1", "2", "1"])
    b = label_map(["2", "1", "3"])
    assert a == b and sorted(a.values()) == [0, 1, 2]


# ------------------------------------------------------------------ what aeon returns


def test_tiny_fixture_pins_the_aeon_return_types(tmp_path):
    """The loader code relies on these shapes/types; fail loudly if aeon ever changes them."""
    from aeon.datasets import load_classification

    raw = tmp_path / "raw"
    (raw / "Tiny").mkdir(parents=True)
    for split in ("TRAIN", "TEST"):
        (raw / "Tiny" / f"Tiny_{split}.ts").write_bytes((FIXTURES / "tiny.ts").read_bytes())
    X, y = load_classification("Tiny", split="train", extract_path=str(raw))
    assert isinstance(X, list) and [x.shape for x in X] == [(2, 4), (2, 3), (2, 4)]
    assert y.tolist() == ["1", "10", "2"] and y.dtype.kind == "U"
    assert np.isnan(X[1][0, 1])
    assert sorted(p.name for p in raw.rglob("*") if p.is_file()) == [
        "Tiny_TEST.ts",
        "Tiny_TRAIN.ts",
    ]

    synth(raw, "Eq", 4, 2, c=2, length=6)
    Xe, _ = load_classification("Eq", split="test", extract_path=str(raw))
    assert isinstance(Xe, np.ndarray) and Xe.shape == (2, 2, 6) and Xe.dtype == np.float64


# ------------------------------------------------------------------ prepare_ts: guards


def test_nan_guard_raises(tmp_path):
    raw = tmp_path / "raw"
    data = synth(raw, "Tiny", 20, 10, c=1, length=8)
    series, labs = data["train"]
    series[3][0, 2] = np.nan
    write_ts(raw, "Tiny", "train", series, labs)
    with pytest.raises(IntegrityError, match="NaN"):
        run_prep(raw, tmp_path, spec_for(20, 10, 8, 1, 3))


def test_nan_in_test_split_also_raises(tmp_path):
    raw = tmp_path / "raw"
    data = synth(raw, "Tiny", 20, 10, c=1, length=8)
    series, labs = data["test"]
    series[0][0, 0] = np.nan
    write_ts(raw, "Tiny", "test", series, labs)
    with pytest.raises(IntegrityError, match="NaN"):
        run_prep(raw, tmp_path, spec_for(20, 10, 8, 1, 3))


def test_inf_guard_raises_even_under_the_interpolation_rule(tmp_path):
    raw = tmp_path / "raw"
    data = synth(raw, "Tiny", 20, 10, c=1, length=8)
    series, labs = data["train"]
    series[1][0, 4] = np.inf
    write_ts(raw, "Tiny", "train", series, labs)
    for rule in ("guard", "interp"):
        with pytest.raises(IntegrityError, match="Inf"):
            run_prep(raw, tmp_path / rule, spec_for(20, 10, 8, 1, 3, nan_rule=rule))


def test_unequal_length_raises_without_the_r4b_rule(tmp_path):
    raw = tmp_path / "raw"
    series = [np.arange(float(L))[None] + i for i, L in enumerate([5, 6, 5, 6] * 5)]
    write_ts(raw, "Tiny", "train", series, ["1", "2"] * 10)
    write_ts(raw, "Tiny", "test", series[:6], ["1", "2"] * 3)
    with pytest.raises(IntegrityError, match="unequal"):
        run_prep(raw, tmp_path, spec_for(20, 6, 6, 1, 2))


def test_counts_asserted(tmp_path):
    """Each published count is checked against the measured raw data; any miss aborts."""
    raw = tmp_path / "raw"
    synth(raw, "Tiny", 40, 10, c=2, length=8)
    good = (40, 10, 8, 2, 3)
    out = run_prep(raw, tmp_path / "ok", spec_for(*good))
    assert json.loads((out / "observed_counts.json").read_text()) == {
        "train": 40, "test": 10, "length": 8, "channels": 2, "classes": 3,
    }  # fmt: skip
    for i, field in enumerate(["train", "test", "length", "channels", "classes"]):
        wrong = list(good)
        wrong[i] += 1
        with pytest.raises(IntegrityError, match=field):
            run_prep(raw, tmp_path / f"bad{i}", spec_for(*wrong))
        assert not (tmp_path / f"bad{i}" / "train.npz").exists()  # nothing half-written


# ------------------------------------------------------------------ prepare_ts: outputs


def test_prepare_ts_output_contract(tmp_path):
    raw = tmp_path / "raw"
    data = synth(raw, "Tiny", 104, 12, c=2, length=9)
    out = run_prep(raw, tmp_path, spec_for(104, 12, 9, 2, 3))

    # n_val = round_half_up(0.1 * 104) = rhu(10.4) = 10 (sklearn's fractional ceil gives 11)
    sizes = {s: load(out, s)[0].shape[0] for s in ("train", "val", "test")}
    assert sizes == {"train": 94, "val": 10, "test": 12}

    for s in sizes:
        x, y = load(out, s)
        assert x.dtype == np.float32 and x.shape[1:] == (2, 9)
        assert y.dtype == np.int64 and set(y) <= {0, 1, 2}
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x.mean(axis=-1), 0, atol=1e-5)
        np.testing.assert_allclose(x.std(axis=-1), 1, atol=1e-5)

    # indices address (published train, then published test); the test split is the published one
    idx = {s: json.loads((out / "splits" / f"{s}.json").read_text())["indices"] for s in sizes}
    assert idx["test"] == list(range(104, 116))
    assert sorted(idx["train"] + idx["val"]) == list(range(104))
    xt, yt = load(out, "test")
    exp = znorm(np.stack([s for s in data["test"][0]]))
    np.testing.assert_array_equal(xt, exp.astype(np.float32))
    assert yt.tolist() == [label_map(data["test"][1])[lab] for lab in data["test"][1]]

    # medprobe and the mu subsample are min(K, n_train) train-split positions
    for name in ("medprobe", "mu_subsample"):
        sub = json.loads((out / f"{name}.json").read_text())["indices"]
        assert sub == list(range(94))
    extra = json.loads((out / "manifest_extra.json").read_text())
    assert extra["label_map"] == {"1": 0, "2": 1, "10": 2}
    stats = json.loads((out / "norm_stats.json").read_text())
    assert stats["ddof"] == 0 and stats["epsilon"] == 1e-8


def test_label_codes_follow_the_numeric_map(tmp_path):
    raw = tmp_path / "raw"
    synth(raw, "Tiny", 30, 6, c=1, length=8, labels=("1", "10", "2"))
    out = run_prep(raw, tmp_path, spec_for(30, 6, 8, 1, 3))
    _, y = load(out, "test")
    assert y.tolist() == [0, 2, 1, 0, 2, 1]  # "1","10","2" -> 0, 2, 1


def test_prepare_ts_is_deterministic_byte_for_byte(tmp_path):
    raw = tmp_path / "raw"
    synth(raw, "Tiny", 40, 10, c=2, length=8)
    a = run_prep(raw, tmp_path / "a", spec_for(40, 10, 8, 2, 3))
    b = run_prep(raw, tmp_path / "b", spec_for(40, 10, 8, 2, 3))
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    for f in files:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


# ------------------------------------------------------------------ R4a: MelbournePedestrian


def test_melbourne_interp_rule(tmp_path):
    raw = tmp_path / "raw"
    nan = np.nan
    train = [
        np.array([[nan, nan, 2.0, nan, nan, 5.0, 3.0, nan]]),  # leading, interior, trailing gaps
        np.array([[1.0, 2.0, 4.0, 3.0, 9.0, 1.0, 0.0, 2.0]]),  # complete
        np.array([[nan] * 8]),  # entirely NaN
        np.array([[nan, 6.0, nan, nan, nan, nan, nan, nan]]),  # a single valid sample
    ] * 5
    test = [train[0], train[1], train[2], train[3]]
    write_ts(raw, "Tiny", "train", train, ["1", "2"] * 10)
    write_ts(raw, "Tiny", "test", test, ["1", "2", "1", "2"])
    spec = spec_for(20, 4, 8, 1, 2, nan_rule="interp")
    out = run_prep(raw, tmp_path, spec)

    # series 0, filled by numpy.interp: nearest value outside the valid range, linear inside
    filled = np.array([2.0, 2.0, 2.0, 3.0, 4.0, 5.0, 3.0, 3.0])
    expected = ((filled - filled.mean()) / (filled.std() + 1e-8)).astype(np.float32)
    xt, _ = load(out, "test")
    np.testing.assert_array_equal(xt[0, 0], expected)
    # statistics come from the filled series (interpolate first), so it is exactly z-scored
    np.testing.assert_allclose(xt[0, 0].mean(), 0, atol=1e-6)
    np.testing.assert_allclose(xt[0, 0].std(), 1, atol=1e-6)
    # a complete series is untouched by the fill
    np.testing.assert_array_equal(xt[1], znorm(test[1][None])[0].astype(np.float32))
    # entirely NaN -> all-zero series, never dropped; one valid sample -> constant -> zeros
    assert (xt[2] == 0).all()
    assert (xt[3] == 0).all()
    xtr, _ = load(out, "train")
    assert xtr.shape[0] == 18 and np.isfinite(xtr).all()  # nothing dropped (20 = 18 + 2 val)

    extra = json.loads((out / "manifest_extra.json").read_text())
    assert extra["n_all_nan_series"] == 5 + 1  # 5 in train, 1 in test
    counts = json.loads((out / "observed_counts.json").read_text())
    assert counts["train"] == 20 and counts["test"] == 4  # the published counts are unchanged


def test_interp_rule_is_not_applied_when_the_slot_has_no_rule(tmp_path):
    """Without nan_rule='interp' the very same file is rejected (the guard is not weakened)."""
    raw = tmp_path / "raw"
    train = [np.array([[1.0, np.nan, 3.0, 4.0]]), np.array([[1.0, 2.0, 3.0, 5.0]])] * 10
    write_ts(raw, "Tiny", "train", train, ["1", "2"] * 10)
    write_ts(raw, "Tiny", "test", train[:4], ["1", "2"] * 2)
    with pytest.raises(IntegrityError, match="NaN"):
        run_prep(raw, tmp_path, spec_for(20, 4, 4, 1, 2))


def test_melbourne_ragged_series_are_nan_padded_then_interpolated(tmp_path):
    """The real MelbournePedestrian test file holds two series shorter than 24 (lengths 9, 21).
    03 R4a does not mention them; the pinned reading: the missing tail is missing data, so pad
    with NaN to L (the train maximum, == the published 24) and let R4a fill it."""
    raw = tmp_path / "raw"
    train = [np.arange(1.0, 9.0) ** 2 * (i % 3 + 1) for i in range(20)]
    train = [t[None] for t in train]
    short = np.array([[3.0, np.nan, 6.0, 4.0, 9.0]])  # 5 of 8 samples, one NaN inside
    test = [train[0], short, train[1], train[2]]
    write_ts(raw, "Tiny", "train", train, ["1", "2"] * 10)
    write_ts(raw, "Tiny", "test", test, ["1", "2", "1", "2"])
    spec = spec_for(20, 4, 8, 1, 2, nan_rule="interp", length_rule="nan_pad")
    out = run_prep(raw, tmp_path, spec)
    xt, _ = load(out, "test")
    filled = np.array([3.0, 4.5, 6.0, 4.0, 9.0, 9.0, 9.0, 9.0])  # interp, then nearest at the end
    expected = ((filled - filled.mean()) / (filled.std() + 1e-8)).astype(np.float32)
    np.testing.assert_allclose(xt[1, 0], expected, atol=1e-6)
    np.testing.assert_allclose(xt[1, 0].mean(), 0, atol=1e-6)
    extra = json.loads((out / "manifest_extra.json").read_text())
    assert extra["n_nan_padded_series"] == 1 and extra["n_all_nan_series"] == 0
    assert json.loads((out / "observed_counts.json").read_text())["length"] == 8


def test_nan_pad_rule_rejects_a_series_longer_than_the_train_maximum(tmp_path):
    raw = tmp_path / "raw"
    train = [np.arange(8.0)[None] * (i + 1) for i in range(20)]
    write_ts(raw, "Tiny", "train", train, ["1", "2"] * 10)
    write_ts(raw, "Tiny", "test", [np.arange(9.0)[None]] * 4, ["1", "2"] * 2)
    spec = spec_for(20, 4, 8, 1, 2, nan_rule="interp", length_rule="nan_pad")
    with pytest.raises(IntegrityError, match="length"):
        run_prep(raw, tmp_path, spec)


def test_nan_pad_requires_the_interpolation_rule():
    with pytest.raises(ValueError, match="nan_pad"):
        spec_for(20, 4, 8, 1, 2, length_rule="nan_pad")


# ------------------------------------------------------------------ R4b: SpokenArabicDigits


def unequal_raw(raw: Path, c: int = 3):
    rng = np.random.default_rng(5)
    lengths_train = [5, 9, 7, 9, 6, 8, 9, 5, 7, 6] * 4
    train = [rng.normal(size=(c, n)) * 2 + 1 for n in lengths_train]
    test = [rng.normal(size=(c, n)) * 2 + 1 for n in [4, 9, 12, 10, 9, 3]]
    write_ts(raw, "Tiny", "train", train, ["1", "10", "2", "10"] * 10)
    write_ts(raw, "Tiny", "test", test, ["1", "10", "2", "10", "1", "2"])
    return train, test


def test_unequal_length_rule_pad_after_normalising_and_crop(tmp_path):
    raw = tmp_path / "raw"
    _, test = unequal_raw(raw)
    spec = spec_for(40, 6, 9, 3, 3, length_rule="max_train")  # L = max over TRAIN = 9
    out = run_prep(raw, tmp_path, spec)
    xt, _ = load(out, "test")
    assert xt.shape == (6, 3, 9) and xt.dtype == np.float32

    # short series: z-normalised over its own valid samples, THEN right zero-padded
    z0 = znorm(test[0])
    np.testing.assert_array_equal(xt[0, :, :4], z0.astype(np.float32))
    assert (xt[0, :, 4:] == 0).all()
    np.testing.assert_allclose(xt[0, :, :4].mean(axis=-1), 0, atol=1e-6)
    np.testing.assert_allclose(xt[0, :, :4].std(axis=-1), 1, atol=1e-6)
    # a series longer than L (test only) is normalised over ALL its samples, then right-cropped
    np.testing.assert_array_equal(xt[2], znorm(test[2])[:, :9].astype(np.float32))
    np.testing.assert_array_equal(xt[3], znorm(test[3])[:, :9].astype(np.float32))
    # exactly L: untouched
    np.testing.assert_array_equal(xt[1], znorm(test[1]).astype(np.float32))

    extra = json.loads((out / "manifest_extra.json").read_text())
    assert extra["n_cropped_series"] == 2
    assert json.loads((out / "observed_counts.json").read_text())["length"] == 9


def test_unequal_length_aborts_when_computed_L_differs_from_published(tmp_path):
    raw = tmp_path / "raw"
    unequal_raw(raw)
    with pytest.raises(IntegrityError, match="length"):
        run_prep(raw, tmp_path, spec_for(40, 6, 93, 3, 3, length_rule="max_train"))
    # the maximum is taken over train only: a longer test series must not define L
    with pytest.raises(IntegrityError, match="length"):
        run_prep(raw, tmp_path / "t", spec_for(40, 6, 12, 3, 3, length_rule="max_train"))


def test_unequal_length_rule_rejects_a_channel_count_mismatch(tmp_path):
    raw = tmp_path / "raw"
    unequal_raw(raw, c=2)
    with pytest.raises(IntegrityError, match="channels"):
        run_prep(raw, tmp_path, spec_for(40, 6, 9, 3, 3, length_rule="max_train"))


# ------------------------------------------------------------------ registration


def test_melbourne_is_the_only_nan_pad_row_and_arabic_the_only_r4b_row():
    specs = {e.slug: e.prep_config for e in (*ucr.ENTRIES, *uea.ENTRIES)}
    assert {s for s, c in specs.items() if c["nan_rule"] == "interp"} == {"melbournepedestrian"}
    assert {s for s, c in specs.items() if c["length_rule"] == "nan_pad"} == {"melbournepedestrian"}
    assert {s for s, c in specs.items() if c["length_rule"] == "max_train"} == {
        "spokenarabicdigits"
    }


def test_every_ts_pool_row_is_registered_with_the_published_counts():
    entries = {e.slug: e for e in (*ucr.ENTRIES, *uea.ENTRIES)}
    assert sorted(entries) == sorted(POOL)
    for slug, (role, aeon_name, counts) in POOL.items():
        e = entries[slug]
        assert (e.domain, e.role) == ("ts", role)
        assert e.raw_subdir == f"ucr_uea/{slug}"
        assert e.published_counts == dict(
            zip(("train", "test", "length", "channels", "classes"), counts, strict=True)
        )
        assert e.meta["name"] == aeon_name
        assert {"slot", "source_url", "loader", "license_note"} <= set(e.meta)
        assert e.meta["loader"] == "aeon==1.6.0"
    # our train/val/test counts in 03 §1b.3 follow from rhu(0.1 * published train)
    for slug, (tr, va, te) in OUR_SPLITS.items():
        pub = entries[slug].published_counts
        assert (tr + va, te) == (pub["train"], pub["test"])


def test_aeon_knows_every_archive_name():
    from aeon.datasets.tsc_datasets import tsc_zenodo

    for slug, (_, aeon_name, _) in POOL.items():
        assert aeon_name in tsc_zenodo
        entry = next(e for e in (*ucr.ENTRIES, *uea.ENTRIES) if e.slug == slug)
        assert entry.meta["source_url"] == f"https://zenodo.org/records/{tsc_zenodo[aeon_name]}"


def test_modules_are_wired_into_the_cli_and_helper_hash(monkeypatch):
    assert {"jepa_mu.data.ucr", "jepa_mu.data.uea"} <= set(registry.ENTRY_MODULES)
    assert "jepa_mu.data.ts_common" in registry.HELPER_MODULES
    assert registry.HELPER_MODULES == tuple(sorted(registry.HELPER_MODULES))
    # editing the shared helper re-versions every TS dataset
    entry = ucr.ENTRIES[0]
    original = registry._module_source
    pv = registry.prep_version(entry)
    monkeypatch.setattr(
        registry,
        "_module_source",
        lambda n: original(n) + ("#x" if n == ts_common.__name__ else ""),
    )
    assert registry.prep_version(entry) != pv
    monkeypatch.setattr(registry, "_module_source", original)
    assert registry.prep_version(entry) == pv


def test_importing_the_entry_modules_registers_all_nine_without_torch():
    code = (
        "import importlib, sys\n"
        "from jepa_mu.data import registry\n"
        "[importlib.import_module(m) for m in registry.ENTRY_MODULES]\n"
        "print(','.join(sorted(registry.REGISTRY)))\n"
        "print('torch' in sys.modules)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], check=False, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    slugs, torch_loaded = r.stdout.split()
    assert set(slugs.split(",")) >= set(POOL)
    assert torch_loaded == "False"


def test_prep_versions_differ_per_dataset():
    entries = [*ucr.ENTRIES, *uea.ENTRIES]
    assert len({registry.prep_version(e) for e in entries}) == len(entries)


# ------------------------------------------------------------------ fetching


class _Resp(io.BytesIO):
    """What ``urlopen`` returns: a readable context manager with ``headers``."""

    def __init__(self, body: bytes):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))}


class FakeZenodo:
    """The HTTP layer for ``fetch_aeon``, faked at its two boundaries.

    ``urllib.request.urlopen`` serves the record JSON (and records the request, so the headers
    can be checked); ``ts_common.fetch_url`` stands in for the resumable downloader and serves
    ``served`` (by default the bytes the record describes; a test swaps in damaged bytes). Like
    the real ``fetch_url``, it returns an existing ``dest`` without touching the network.
    """

    ID = 4242

    def __init__(self, monkeypatch, files: dict[str, bytes], record_id: int = ID):
        self.record_id = record_id
        self.served = dict(files)
        self.record = {
            "files": [
                {
                    "key": key,
                    "size": len(body),
                    "checksum": "md5:" + hashlib.md5(body).hexdigest(),
                    "links": {"self": self.url(key)},
                }
                for key, body in files.items()
            ]
        }
        self.api_requests: list = []
        self.downloads: list[tuple[str, Path]] = []
        monkeypatch.setattr(urllib.request, "urlopen", self._urlopen)
        monkeypatch.setattr(ts_common, "fetch_url", self._fetch_url)

    def url(self, key: str) -> str:
        return f"https://zenodo.org/api/records/{self.record_id}/files/{key}/content"

    def _urlopen(self, request, timeout=None):
        assert request.full_url == f"https://zenodo.org/api/records/{self.record_id}"
        self.api_requests.append(request)
        return _Resp(json.dumps(self.record).encode())

    def _fetch_url(self, url, dest, sha256=None, **kwargs):
        dest = Path(dest)
        self.downloads.append((url, dest))
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(self.served[url.rsplit("/files/", 1)[1].removesuffix("/content")])
        return dest


@pytest.fixture
def aeon_cannot_download(monkeypatch):
    import aeon.datasets._data_loaders as dl

    def refuse(*a, **k):
        pytest.fail("aeon touched the network")

    monkeypatch.setattr(dl, "_download_all_zenodo_files", refuse)
    monkeypatch.setattr(dl, "_get_data_home", lambda: pytest.fail("aeon default cache used"))


def tiny_record_files(tmp_path: Path, name: str = "Tiny") -> dict[str, bytes]:
    """TRAIN + TEST + an ``_eq`` variant, as the real records ship them."""
    src = tmp_path / "zsrc"
    synth(src, name, 6, 4, c=1, length=8)
    synth(src, name + "_eq", 6, 4, c=1, length=8, seed=1)
    return {p.name: p.read_bytes() for p in sorted((src / name).glob("*.ts"))} | {
        p.name: p.read_bytes() for p in sorted((src / (name + "_eq")).glob("*.ts"))
    }


@pytest.fixture
def raw_dir(tmp_path) -> Path:
    raw = tmp_path / "data" / "raw" / "ucr_uea" / ".tiny.partial"
    raw.mkdir(parents=True)
    return raw


@pytest.fixture
def tiny_zenodo(tmp_path, monkeypatch, aeon_cannot_download):
    from aeon.datasets import tsc_datasets

    monkeypatch.setitem(tsc_datasets.tsc_zenodo, "Tiny", FakeZenodo.ID)
    return FakeZenodo(monkeypatch, tiny_record_files(tmp_path))


def test_fetch_lands_every_record_file_byte_identical_and_parseable(tiny_zenodo, raw_dir):
    ts_common.fetch_aeon("Tiny", raw_dir)
    got = {p.name: p.read_bytes() for p in (raw_dir / "Tiny").iterdir()}
    assert got == tiny_zenodo.served  # TRAIN, TEST and both _eq files, nothing else
    assert sorted(got) == ["Tiny_TEST.ts", "Tiny_TRAIN.ts", "Tiny_eq_TEST.ts", "Tiny_eq_TRAIN.ts"]
    # the resumable cache is outside every raw dir, keyed by record id
    cache = raw_dir.parents[2] / "downloads" / f"zenodo-{FakeZenodo.ID}"
    assert sorted(p.name for p in cache.iterdir()) == sorted(got)
    assert {d for _, d in tiny_zenodo.downloads} == {cache / k for k in got}
    assert all(url == tiny_zenodo.url(d.name) for url, d in tiny_zenodo.downloads)


def test_fetch_asks_zenodo_without_identifying_the_user(tiny_zenodo, raw_dir):
    ts_common.fetch_aeon("Tiny", raw_dir)
    (request,) = tiny_zenodo.api_requests
    headers = {k.lower(): v for k, v in request.header_items()}
    assert headers["accept"] == "application/json"
    assert headers["user-agent"] and "@" not in headers["user-agent"]
    assert set(headers) <= {"accept", "user-agent"}


def test_fetch_parses_both_splits_so_a_bad_test_file_is_never_pinned(
    tmp_path, monkeypatch, aeon_cannot_download, raw_dir
):
    """Right size and right md5 but not a ``.ts`` file: only the parse can catch this."""
    from aeon.datasets import tsc_datasets

    monkeypatch.setitem(tsc_datasets.tsc_zenodo, "Tiny", FakeZenodo.ID)
    files = tiny_record_files(tmp_path)
    files["Tiny_TEST.ts"] = files["Tiny_TEST.ts"][:-40] + b"1.0,2.0,3\n"  # ragged last row
    FakeZenodo(monkeypatch, files)
    with pytest.raises(IntegrityError, match=r"Tiny.*TEST"):
        ts_common.fetch_aeon("Tiny", raw_dir)


def test_truncated_file_raises_and_leaves_nothing(tiny_zenodo, raw_dir):
    """The Wafer/Crop/Melbourne bug: the connection dropped and the file is short."""
    full = tiny_zenodo.served["Tiny_TEST.ts"]
    tiny_zenodo.served["Tiny_TEST.ts"] = full[: len(full) // 2]
    with pytest.raises(IntegrityError) as e:
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert "Tiny_TEST.ts" in str(e.value)
    assert str(len(full)) in str(e.value) and str(len(full) // 2) in str(e.value)
    assert list(raw_dir.rglob("*")) == []  # not even the files that were fine
    cache = raw_dir.parents[2] / "downloads" / f"zenodo-{FakeZenodo.ID}"
    assert any(d.name == "Tiny_TEST.ts" for _, d in tiny_zenodo.downloads)  # it was fetched...
    assert not (cache / "Tiny_TEST.ts").exists()  # ...and a bad prefix is never resumed again


def test_wrong_md5_at_the_right_size_raises(tiny_zenodo, raw_dir):
    body = bytearray(tiny_zenodo.served["Tiny_TRAIN.ts"])
    body[-3] ^= 0x01
    tiny_zenodo.served["Tiny_TRAIN.ts"] = bytes(body)
    with pytest.raises(IntegrityError, match=r"md5.*Tiny_TRAIN\.ts|Tiny_TRAIN\.ts.*md5"):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert list(raw_dir.rglob("*")) == []
    cache = raw_dir.parents[2] / "downloads" / f"zenodo-{FakeZenodo.ID}"
    assert any(d.name == "Tiny_TRAIN.ts" for _, d in tiny_zenodo.downloads)
    assert not (cache / "Tiny_TRAIN.ts").exists()


def test_a_rerun_after_a_bad_download_fetches_it_again(tiny_zenodo, raw_dir):
    good = tiny_zenodo.served["Tiny_TEST.ts"]
    tiny_zenodo.served["Tiny_TEST.ts"] = good[:-5]
    with pytest.raises(IntegrityError):
        ts_common.fetch_aeon("Tiny", raw_dir)
    tiny_zenodo.served["Tiny_TEST.ts"] = good
    ts_common.fetch_aeon("Tiny", raw_dir)
    assert (raw_dir / "Tiny" / "Tiny_TEST.ts").read_bytes() == good


@pytest.mark.parametrize("field", ["checksum", "size", "key"])
def test_record_file_without_a_required_field_raises(tiny_zenodo, raw_dir, field):
    del tiny_zenodo.record["files"][1][field]
    with pytest.raises(IntegrityError, match=field):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert list(raw_dir.rglob("*")) == []


def test_record_file_without_links_self_raises(tiny_zenodo, raw_dir):
    del tiny_zenodo.record["files"][0]["links"]["self"]
    with pytest.raises(IntegrityError, match="links"):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert tiny_zenodo.downloads == [] and list(raw_dir.rglob("*")) == []


@pytest.mark.parametrize(
    "checksum",
    [
        "d41d8cd98f00b204e9800998ecf8427e",
        "nosuchalgo:abcd",
        "md5:",
        "shake_128:abcd",  # hashlib.new accepts it, but its hexdigest needs a length
        "shake_256:abcd",
    ],
)
def test_unusable_checksum_raises(tiny_zenodo, raw_dir, checksum):
    tiny_zenodo.record["files"][0]["checksum"] = checksum
    with pytest.raises(IntegrityError, match="checksum"):
        ts_common.fetch_aeon("Tiny", raw_dir)


@pytest.mark.parametrize("key", ["../evil.ts", "sub/evil.ts", "/abs.ts", ""])
def test_record_key_may_not_escape_the_dataset_dir(tiny_zenodo, raw_dir, key):
    tiny_zenodo.record["files"][0]["key"] = key
    with pytest.raises(IntegrityError, match="key"):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert list(raw_dir.rglob("*")) == []


def test_record_without_files_raises(tiny_zenodo, raw_dir):
    tiny_zenodo.record["files"] = []
    with pytest.raises(IntegrityError, match="no files"):
        ts_common.fetch_aeon("Tiny", raw_dir)


def test_record_missing_the_base_files_raises(tiny_zenodo, raw_dir):
    tiny_zenodo.record["files"] = [
        f for f in tiny_zenodo.record["files"] if f["key"] != "Tiny_TRAIN.ts"
    ]
    with pytest.raises(IntegrityError, match=r"aeon did not produce.*Tiny_TRAIN\.ts"):
        ts_common.fetch_aeon("Tiny", raw_dir)


def test_dataset_unknown_to_aeon_raises_naming_it(tmp_path, monkeypatch, raw_dir):
    FakeZenodo(monkeypatch, {})  # any network use would be a failure of the lookup
    with pytest.raises(IntegrityError, match="NoSuchDataset"):
        ts_common.fetch_aeon("NoSuchDataset", raw_dir)


def test_record_json_cut_short_raises(tiny_zenodo, raw_dir, monkeypatch):
    body = json.dumps(tiny_zenodo.record).encode()

    def short(request, timeout=None):
        resp = _Resp(body[: len(body) // 2])
        resp.headers["Content-Length"] = str(len(body))  # the server promised more
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", short)
    with pytest.raises(IntegrityError, match="record"):
        ts_common.fetch_aeon("Tiny", raw_dir)


@pytest.fixture
def slept(monkeypatch) -> list[float]:
    """Record the retry backoff instead of sleeping it."""
    delays: list[float] = []
    monkeypatch.setattr(ts_common.time, "sleep", delays.append)
    return delays


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://zenodo.org/api/records/4242", code, "x", {}, None)


def _flaky(zenodo: FakeZenodo, monkeypatch, errors: list[BaseException]) -> list:
    """``urlopen`` raises ``errors`` in turn, then serves the record. Returns the call log."""
    calls: list = []

    def urlopen(request, timeout=None):
        calls.append(request)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return zenodo._urlopen(request, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_network_failure_on_the_record_is_a_download_error(
    tiny_zenodo, raw_dir, monkeypatch, slept
):
    def down(request, timeout=None):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(urllib.request, "urlopen", down)
    with pytest.raises(DownloadError, match="record"):
        ts_common.fetch_aeon("Tiny", raw_dir)


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("no route"),
        TimeoutError("timed out"),
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"{"),
        _http_error(503),
        _http_error(500),
    ],
    ids=lambda e: type(e).__name__ + str(getattr(e, "code", "")),
)
def test_a_transient_record_error_is_retried_with_backoff(
    tiny_zenodo, raw_dir, monkeypatch, slept, error
):
    calls = _flaky(tiny_zenodo, monkeypatch, [error, error])
    ts_common.fetch_aeon("Tiny", raw_dir)  # third attempt succeeds
    assert len(calls) == 1 + ts_common.RECORD_RETRIES == 3
    assert slept == [ts_common.RECORD_BACKOFF, 2 * ts_common.RECORD_BACKOFF]
    assert (raw_dir / "Tiny" / "Tiny_TRAIN.ts").is_file()


def test_the_record_request_gives_up_after_the_retries_and_says_so(
    tiny_zenodo, raw_dir, monkeypatch, slept
):
    calls = _flaky(tiny_zenodo, monkeypatch, [_http_error(502)] * 10)
    with pytest.raises(DownloadError, match=r"record.*502.*3 attempts"):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert len(calls) == 3 and len(slept) == 2


@pytest.mark.parametrize(
    "error",
    [
        _http_error(404),
        _http_error(403),
        _http_error(429),
        urllib.error.URLError(ssl.SSLCertVerificationError("bad certificate")),
        PermissionError("denied"),
    ],
    ids=lambda e: type(e).__name__ + str(getattr(e, "code", "")),
)
def test_a_permanent_record_error_fails_at_once(tiny_zenodo, raw_dir, monkeypatch, slept, error):
    calls = _flaky(tiny_zenodo, monkeypatch, [error, error])
    with pytest.raises(DownloadError, match="record"):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert len(calls) == 1 and slept == []


def test_malformed_record_json_is_not_retried(tiny_zenodo, raw_dir, monkeypatch, slept):
    calls: list = []

    def garbage(request, timeout=None):
        calls.append(request)
        return _Resp(b"<html>not json</html>")

    monkeypatch.setattr(urllib.request, "urlopen", garbage)
    with pytest.raises(IntegrityError, match="not valid JSON"):
        ts_common.fetch_aeon("Tiny", raw_dir)
    assert len(calls) == 1 and slept == []


def test_the_four_good_manifests_stay_valid(tiny_zenodo, raw_dir):
    """Same set of files, same bytes in raw/ as aeon's own downloader wrote."""
    ts_common.fetch_aeon("Tiny", raw_dir)
    assert sorted(registry._hash_tree(raw_dir)) == [f"Tiny/{k}" for k in sorted(tiny_zenodo.served)]
    assert registry._hash_tree(raw_dir) == {
        f"Tiny/{k}": hashlib.sha256(b).hexdigest() for k, b in tiny_zenodo.served.items()
    }


def test_prep_never_downloads(tmp_path, monkeypatch):
    import aeon.datasets._data_loaders as dl

    monkeypatch.setattr(
        dl, "_download_all_zenodo_files", lambda *a, **k: pytest.fail("prep tried to download")
    )
    raw = tmp_path / "raw"
    synth(raw, "Tiny", 40, 10, c=1, length=8)
    run_prep(raw, tmp_path, spec_for(40, 10, 8, 1, 3))


@pytest.mark.parametrize("present", [(), ("TRAIN",), ("TEST",)])
def test_load_raw_without_the_base_files_never_reaches_aeon(
    tmp_path, aeon_cannot_download, present
):
    """A direct call must fail on the missing file, not fall through to aeon's downloader."""
    raw = tmp_path / "raw"
    (raw / "Tiny").mkdir(parents=True)
    for split in present:
        (raw / "Tiny" / f"Tiny_{split}.ts").write_bytes(b"")
    missing = {"TRAIN", "TEST"} - set(present)
    with pytest.raises(IntegrityError, match="|".join(f"Tiny_{m}.ts" for m in sorted(missing))):
        ts_common._load_raw(raw, "Tiny", "train")


def test_prepare_ts_on_an_empty_raw_dir_never_reaches_aeon(tmp_path, aeon_cannot_download):
    with pytest.raises(IntegrityError, match=r"Tiny_TRAIN\.ts"):
        run_prep(tmp_path / "empty", tmp_path, spec_for(40, 10, 8, 1, 3))


def test_a_test_label_unseen_in_train_aborts(tmp_path):
    """The map is built from train + test; a test-only label must not slip into it."""
    raw = tmp_path / "raw"
    rng = np.random.default_rng(0)
    for split, labels in (("train", ["1", "10"] * 20), ("test", ["1", "10", "2"] * 4)):
        series = [rng.normal(size=(1, 8)) for _ in labels]
        write_ts(raw, "Tiny", split, series, labels)
    with pytest.raises(IntegrityError, match=r"label.*'2'.*not in train"):
        run_prep(raw, tmp_path, spec_for(40, 12, 8, 1, 3))


# ------------------------------------------------------------------ through the registry

_STATE: dict = {}
_INT_SPEC = spec_for(104, 12, 9, 2, 3)


def _int_fetch(raw_dir: Path) -> None:
    src = _STATE["src"]
    for p in src.rglob("*.ts"):
        dest = raw_dir / p.relative_to(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())


def _int_prep(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, _INT_SPEC)


def _int_entry() -> DatasetEntry:
    return DatasetEntry(
        slug="tinyts",
        domain="ts",
        role="fixture",
        fetch=_int_fetch,
        prep=_int_prep,
        published_counts=dict(_INT_SPEC.published_counts),
        prep_config=_INT_SPEC.config(),
        meta={"name": "Tiny", "source_url": "file://fixture", "license_note": "none",
              "loader": "aeon", "slot": "TS-X"},
        raw_subdir="ucr_uea/tinyts",
    )  # fmt: skip


@pytest.fixture
def int_entry(tmp_path):
    src = tmp_path / "src"
    synth(src, "Tiny", 104, 12, c=2, length=9)
    _STATE["src"] = src
    return registry.register(_int_entry())


def test_a_failing_prep_leaves_no_scratch_directory(int_entry, data_root, monkeypatch):
    def failing_prep(raw_dir, out_dir, spec):
        (out_dir / "half-written.npz").write_bytes(b"x")  # _run_prep made out_dir already
        raise IntegrityError("prep blew up")

    monkeypatch.setattr(sys.modules[__name__], "prepare_ts", failing_prep)
    with pytest.raises(IntegrityError, match="prep blew up"):
        build_processed("tinyts", data_root)
    processed = data_root / "processed" / "tinyts"
    assert not processed.exists() or list(processed.iterdir()) == []


def _fail_prep(raw_dir: Path, out_dir: Path) -> None:
    raise AssertionError("a record that fails to parse must never reach prep")


def test_a_record_that_fails_to_parse_leaves_no_partial_dir_and_no_manifest(
    tmp_path, monkeypatch, aeon_cannot_download, data_root
):
    """Through the registry's TOFU path with the real ``fetch_aeon``: nothing is pinned."""
    from aeon.datasets import tsc_datasets

    monkeypatch.setitem(tsc_datasets.tsc_zenodo, "Tiny", FakeZenodo.ID)
    files = tiny_record_files(tmp_path)
    files["Tiny_TEST.ts"] = files["Tiny_TEST.ts"][:-40] + b"1.0,2.0,3\n"  # ragged last row
    zenodo = FakeZenodo(monkeypatch, files)
    spec = spec_for(6, 4, 8, 1, 3)
    registry.register(
        DatasetEntry(
            slug="tinyts",
            domain="ts",
            role="fixture",
            fetch=functools.partial(ts_common.fetch_aeon, "Tiny"),
            prep=_fail_prep,
            published_counts=dict(spec.published_counts),
            prep_config=spec.config(),
            meta={"name": "Tiny", "source_url": "file://fixture", "license_note": "none",
                  "loader": "aeon", "slot": "TS-X"},
            raw_subdir="ucr_uea/tinyts",
        )
    )  # fmt: skip
    for call in (ensure_raw, build_processed):
        with pytest.raises(IntegrityError, match=r"Tiny.*TEST.*does not parse"):
            call("tinyts", data_root)
        parent = data_root / "raw" / "ucr_uea"
        assert not (parent / ".tinyts.partial").exists()
        assert not (parent / "tinyts").exists()
        assert not registry.manifest_path("tinyts", data_root).exists()
        assert not (data_root / "processed").exists()
    assert zenodo.api_requests  # the fetch really ran, so the assertions above are not vacuous


def test_build_verify_rebuild_and_manifest_through_the_registry(int_entry, data_root):
    out = build_processed("tinyts", data_root)
    verify("tinyts", data_root)
    rebuild_check("tinyts", data_root)
    m = read_manifest("tinyts", data_root)
    assert m["label_map"] == {"1": 0, "2": 1, "10": 2}
    assert m["split_counts"] == {"train": 94, "val": 10, "test": 12}
    assert m["published_counts"]["channels"] == 2
    assert sorted(m["raw_sha256"]) == ["Tiny/Tiny_TEST.ts", "Tiny/Tiny_TRAIN.ts"]
    x, y = load_split("tinyts", "train", data_root)
    assert x.dtype == np.float32 and x.shape == (94, 2, 9) and y.dtype == np.int64
    assert out.parent.name == "tinyts"
    # raw is read-only after the TOFU hash and prep still works on a re-run from raw
    raw = registry.raw_dir(int_entry, data_root)
    assert not (raw / "Tiny" / "Tiny_TRAIN.ts").stat().st_mode & 0o222
    # the digest of the file bytes is what the manifest recorded
    digest = hashlib.sha256((raw / "Tiny" / "Tiny_TRAIN.ts").read_bytes()).hexdigest()
    assert m["raw_sha256"]["Tiny/Tiny_TRAIN.ts"] == digest


def test_label_map_lands_in_manifest_extra_and_is_checked(int_entry, data_root):
    build_processed("tinyts", data_root)
    p = registry.manifest_path("tinyts", data_root)
    m = json.loads(p.read_text())
    m["label_map"] = {"1": 0, "10": 1, "2": 2}  # a tampered, lexicographic map
    p.write_text(canonical_json(m))
    with pytest.raises(IntegrityError, match="label_map"):
        verify("tinyts", data_root)


# ------------------------------------------------------------------ the one real download


@pytest.mark.network
def test_pendigits_real_fetch(tmp_path):
    """Real path end to end: Zenodo record + size/md5 via fetch_url, TOFU, prep, verify.

    Published counts 7,494 / 3,498, 2 channels x 8 samples, 10 classes (03 §1b.3). No mu.
    """
    registry.register(next(e for e in uea.ENTRIES if e.slug == "pendigits"))
    root = tmp_path / "data"
    build_processed("pendigits", root)
    verify("pendigits", root)
    m = read_manifest("pendigits", root)
    assert m["published_counts"] == {
        "train": 7494, "test": 3498, "length": 8, "channels": 2, "classes": 10,
    }  # fmt: skip
    assert m["split_counts"] == {"train": 6745, "val": 749, "test": 3498}
    assert m["label_map"] == {str(i): i for i in range(10)}
    for split, n in m["split_counts"].items():
        x, y = load_split("pendigits", split, root)
        assert x.shape == (n, 2, 8) and x.dtype == np.float32 and y.dtype == np.int64
        assert np.isfinite(x).all()
    raw = registry.raw_dir(registry.get_entry("pendigits"), root)
    assert {p.relative_to(raw).parts[0] for p in raw.rglob("*") if p.is_file()} == {"PenDigits"}
    assert sorted(p.name for p in (root / "raw").iterdir()) == ["ucr_uea"]  # nothing else created
