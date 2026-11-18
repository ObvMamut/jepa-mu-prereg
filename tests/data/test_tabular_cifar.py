"""Task 9: OpenML tabular loaders and the CIFAR-100 anchor (03 §1b, §2.3, §2.4, §3.3, §3.4).

No network. ``tabular.fetch_openml`` is replaced by a wrapper that writes a tiny OpenML cache (real
ARFF, description, features and qualities records) into ``data_home`` and then calls sklearn's REAL
``fetch_openml`` on it, so sklearn's own ARFF parser, md5 check, category handling and sparse
target path are what the loader meets (and "nothing is written outside the raw dir" and "prep never
writes into the read-only raw dir" are real checks). CIFAR-100 is a tiny tarball of pickles served
with ``Path.as_uri()``. The real downloads happen in the Task 9 validation run, not here.
"""

import gzip
import hashlib
import io
import json
import pickle
import tarfile
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import fetch_openml as real_fetch_openml

from jepa_mu.data import cifar, registry, tabular
from jepa_mu.data.registry import (
    DatasetEntry,
    IntegrityError,
    build_processed,
    load_arrays,
    load_split,
    read_manifest,
    rebuild_check,
    verify,
)
from jepa_mu.data.splits import read_index_file, tabular_split
from jepa_mu.data.tabular import TabSpec
from jepa_mu.utils.numeric import round_half_up

# ------------------------------------------------------------------ the pool, transcribed from 03

# slug -> (role, slot, OpenML id, name, version, rows, numeric, categorical, classes, splits)
TAB_POOL = {
    "adult": ("primary", "TAB-1", 1590, "adult", 2, 48842, 6, 8, 2, (35167, 3907, 9768)),
    "helena": ("primary", "TAB-2", 41169, "helena", 1, 65196, 27, 0, 100, (46941, 5216, 13039)),
    "jannis": ("primary", "TAB-3", 41168, "jannis", 1, 83733, 54, 0, 4, (60287, 6699, 16747)),
    "higgs": ("alternate", "TAB-alt", 23512, "higgs", 2, 98050, 28, 0, 2, (70596, 7844, 19610)),
    "aloi": ("alternate", "TAB-alt", 1592, "aloi", 1, 108000, 128, 0, 1000, (77760, 8640, 21600)),
}  # fmt: skip


# slug -> (file_id, md5_checksum), copied from the cached OpenML description records
OPENML_FILES = {
    "adult": ("1595261", "bb6510925e5d4b23d136715febb2cdf5"),
    "helena": ("19335692", "59aa07f11a37efd3c183b505c3ced558"),
    "jannis": ("19335691", "d746ee8959c97962216063096aa3be5f"),
    "higgs": ("2063675", "1a216f3bb3f6a961b4023179fca78452"),
    "aloi": ("1595682", "8f8c7c20a27a2a27fa78bfd4221fdba6"),
}


def test_pool_rows_match_the_spec_tables():
    assert set(tabular.POOL) == set(TAB_POOL)
    for slug, (role, slot, data_id, name, ver, rows, nnum, ncat, ncls, splits) in TAB_POOL.items():
        spec, got_role, got_slot = tabular.POOL[slug]
        assert (got_role, got_slot) == (role, slot)
        assert (spec.data_id, spec.name, spec.version) == (data_id, name, ver)
        assert (spec.rows, spec.numeric, spec.categorical, spec.classes) == (
            rows, nnum, ncat, ncls,
        )  # fmt: skip
        assert spec.splits == splits
        assert (spec.file_id, spec.md5_checksum) == OPENML_FILES[slug]
        assert spec.published_counts() == {
            "rows": rows, "features": nnum + ncat, "numeric": nnum, "categorical": ncat,
            "classes": ncls,
        }  # fmt: skip


def test_split_counts_are_round_half_up_arithmetic_not_sklearn_ceil():
    """Flag 23: the pinned counts are rhu(0.2 n) and rhu(0.1 (n - test)); Adult is 9,768 not 9,769."""
    for slug, row in TAB_POOL.items():
        rows, splits = row[5], row[9]
        n_test = round_half_up(Fraction(2, 10) * rows)
        n_val = round_half_up(Fraction(1, 10) * (rows - n_test))
        assert splits == (rows - n_test - n_val, n_val, n_test), slug
    # and tabular_split really produces them on Adult-sized labels (76 / 24 class balance)
    y = np.repeat([0, 1], [37155, 11687])
    tr, va, te = tabular_split(y)
    assert (len(tr), len(va), len(te)) == (35167, 3907, 9768)


def test_cifar_is_registered_and_its_smoke_cells_are_not_datasets():
    entry = cifar.ENTRY
    assert (entry.slug, entry.domain, entry.role) == ("cifar100", "anchor", "anchor")
    assert entry.published_counts["classes"] == 100
    assert entry.raw_subdir is None  # one raw dir per dataset: data/raw/cifar100
    # cifar100ctx* / cifar100pis* are mu cells over this dataset's arrays, not datasets
    assert [e.slug for e in cifar.ENTRIES] == ["cifar100"]
    for module in ("jepa_mu.data.tabular", "jepa_mu.data.cifar"):
        assert module in registry.ENTRY_MODULES


def test_real_tabular_entries_are_declared():
    assert [e.slug for e in tabular.ENTRIES] == list(TAB_POOL)
    for e in tabular.ENTRIES:
        assert e.domain == "tab" and e.raw_subdir is None  # data/raw/<slug>
        assert e.role == TAB_POOL[e.slug][0]
        assert e.published_counts == tabular.POOL[e.slug][0].published_counts()


# ------------------------------------------------------------------ a fake OpenML cache


N = 200
FILE_ID = "12345"
CALLS: list[dict] = []


def make_table(seed=0, n=N):
    """Columns interleave num/cat: a (NaNs), cat1 (declared 4 levels, NaNs), b, c (constant), cat2.

    ``cat1`` is declared as [z, m, a, unused]: not alphabetical, with a level that never occurs.
    """
    rng = np.random.default_rng(seed)
    a = np.round(rng.normal(10.0, 3.0, n), 3)
    a[rng.choice(n, 12, replace=False)] = np.nan
    b = rng.integers(0, 50, n).astype("int64")
    c = np.full(n, 5.0)
    v1 = rng.choice(["z", "m", "a"], size=n, p=[0.6, 0.3, 0.1]).astype(object)
    v1[rng.choice(n, 10, replace=False)] = None
    cat1 = pd.Categorical(v1, categories=["z", "m", "a", "unused"])
    cat2 = pd.Categorical(rng.choice(["x", "y"], size=n), categories=["x", "y"])
    X = pd.DataFrame({"a": a, "cat1": cat1, "b": b, "c": c, "cat2": cat2})
    labels = np.repeat(["10", "2", "7"], [100, 60, 40])
    y = pd.Series(
        pd.Categorical(rng.permutation(labels), categories=["10", "2", "7"]), name="class"
    )
    return X, y


def _cell(v) -> str:
    if pd.isna(v):
        return "?"
    return (
        str(v)
        if isinstance(v, str)
        else repr(float(v))
        if isinstance(v, float | np.floating)
        else str(int(v))
    )


def build_arff(X: pd.DataFrame, y, name: str, sparse: bool) -> bytes:
    """A real ARFF file (dense, or sparse with zeros left out) for sklearn's own parser."""
    y = pd.Series(y)
    lines = [f"@RELATION {name}"]
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            lines.append(f"@ATTRIBUTE {c} {{{','.join(map(str, X[c].cat.categories))}}}")
        else:
            lines.append(f"@ATTRIBUTE {c} NUMERIC")
    if isinstance(y.dtype, pd.CategoricalDtype):
        lines.append(f"@ATTRIBUTE class {{{','.join(map(str, y.cat.categories))}}}")
    else:
        lines.append("@ATTRIBUTE class NUMERIC")
    lines.append("@DATA")
    for i in range(len(X)):
        cells = [_cell(X[c].iloc[i]) for c in X.columns] + [_cell(y.iloc[i])]
        if sparse:
            cells = [f"{j} {v}" for j, v in enumerate(cells) if v not in ("0", "0.0")]
            lines.append("{" + ", ".join(cells) + "}")
        else:
            lines.append(",".join(cells))
    return ("\n".join(lines) + "\n").encode()


class FakeOpenML:
    """Writes the OpenML cache sklearn expects (description, features, qualities, ARFF) into
    ``data_home`` once, then hands over to the REAL ``fetch_openml``, so the real ARFF parser,
    the real md5 check and the real category handling are what the loader sees. Records calls."""

    def __init__(self, X, y, *, name="faketab", version="3", sparse=False, levels=None, **desc):
        self.X, self.y, self.name, self.version, self.sparse = X, y, name, version, sparse
        self.levels, self.desc = levels or {}, desc  # levels: override the declared nominal_value
        self.arff = build_arff(X, y, name, sparse)
        self.md5 = hashlib.md5(self.arff).hexdigest()

    def _put(self, root: Path, rel: str, payload: bytes | dict) -> None:
        path = root / f"{rel}.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        with gzip.GzipFile(path, "wb") as f:  # header carries the write time, like sklearn's
            f.write(data)

    def _features(self) -> dict:
        feats, cols = [], [*self.X.columns, "class"]
        for i, c in enumerate(cols):
            col = self.y if c == "class" else self.X[c]
            f = {"index": str(i), "name": c, "is_target": str(c == "class").lower(),
                 "is_ignore": "false", "is_row_identifier": "false",
                 "number_of_missing_values": str(int(pd.isna(col).sum()))}  # fmt: skip
            if isinstance(col.dtype, pd.CategoricalDtype):
                f["data_type"] = "nominal"
                f["nominal_value"] = self.levels.get(c, [str(v) for v in col.cat.categories])
            else:
                f["data_type"] = "numeric"
            feats.append(f)
        return {"data_features": {"feature": feats}}

    def _description(self, data_id) -> dict:
        ext = "sparse_arff" if self.sparse else "arff"
        return {"data_set_description": {
            "id": str(data_id), "name": self.name, "version": self.version, "status": "active",
            "format": "Sparse_ARFF" if self.sparse else "ARFF", "licence": "Public",
            "url": f"https://api.openml.org/data/v1/download/{FILE_ID}/{self.name}.{ext}",
            "file_id": FILE_ID, "md5_checksum": self.md5, "default_target_attribute": "class",
            "description": "a description OpenML may edit", "tag": ["study_1"],
            **self.desc,
        }}  # fmt: skip

    def __call__(self, data_id=None, *, as_frame="auto", data_home=None, parser="auto", **kw):
        CALLS.append(
            {"data_id": data_id, "as_frame": as_frame, "data_home": Path(data_home),
             "parser": parser, **kw}
        )  # fmt: skip
        root = Path(data_home) / "openml" / "openml.org"
        if not (root / "api" / "v1" / "json" / "data" / f"{data_id}.gz").exists():
            api = root / "api" / "v1" / "json" / "data"
            ext = "sparse_arff" if self.sparse else "arff"
            self._put(root, f"data/v1/download/{FILE_ID}/{self.name}.{ext}", self.arff)
            self._put(api, f"features/{data_id}", self._features())
            self._put(
                api, f"qualities/{data_id}",
                {"data_qualities": {"quality": [
                    {"name": "NumberOfInstances", "value": str(len(self.X))},
                    {"name": "NumberOfFeatures", "value": str(self.X.shape[1] + 1)},
                ]}},
            )  # fmt: skip
            self._put(api, str(data_id), self._description(data_id))
        return real_fetch_openml(
            data_id=data_id, as_frame=as_frame, data_home=data_home, parser=parser, **kw
        )


_X0, _Y0 = make_table()
SPEC = TabSpec(
    slug="faketab", data_id=999, name="faketab", version=3, file_id=FILE_ID,
    md5_checksum=FakeOpenML(_X0, _Y0).md5, rows=N, numeric=3, categorical=2, classes=3,
    splits=(144, 16, 40),
)  # fmt: skip


@pytest.fixture
def fake(monkeypatch):
    CALLS.clear()
    X, y = make_table()
    f = FakeOpenML(X, y)
    monkeypatch.setattr(tabular, "fetch_openml", f)
    return f


def run_prep(tmp_path, spec=SPEC, name="p"):
    raw, out = tmp_path / name / "raw", tmp_path / name / "out"
    raw.mkdir(parents=True)
    out.mkdir()
    tabular.fetch_tab(spec, raw)
    tabular.prepare_tab(raw, out, spec)
    return raw, out


def npz(out: Path, split: str) -> dict:
    with np.load(out / f"{split}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def extra(out: Path) -> dict:
    return json.loads((out / "manifest_extra.json").read_text())


def idx(out: Path, split: str) -> np.ndarray:
    return read_index_file(out / "splits" / f"{split}.json")


def scatter(out: Path, key: str) -> np.ndarray:
    """Re-assemble the full-dataset array of ``key`` from the three splits and their index files."""
    parts = {s: npz(out, s)[key] for s in ("train", "val", "test")}
    full = np.empty((N, *parts["train"].shape[1:]), dtype=parts["train"].dtype)
    for s, arr in parts.items():
        full[idx(out, s)] = arr
    return full


# ------------------------------------------------------------------ the five named tests


def test_categorical_nan_is_own_level(fake, tmp_path):
    X, _ = fake.X, fake.y
    _, out = run_prep(tmp_path)
    tab = extra(out)["tabular"]
    assert tab["categorical_columns"] == ["cat1", "cat2"]  # frame order, numerics excluded
    # declared (ARFF) order, `__missing__` appended last and only where a NaN occurs (R6)
    assert tab["levels"]["cat1"] == ["z", "m", "a", "unused", "__missing__"]
    assert tab["levels"]["cat2"] == ["x", "y"]
    cat = scatter(out, "cat")
    assert cat.dtype == np.int64 and cat.shape == (N, 2)
    raw_codes = X["cat1"].cat.codes.to_numpy()
    nan_rows = raw_codes == -1
    assert nan_rows.sum() == 10
    assert (cat[nan_rows, 0] == 4).all()  # NaN -> its own level, never imputed with the mode
    assert (cat[~nan_rows, 0] == raw_codes[~nan_rows]).all()
    train_cat = npz(out, "train")["cat"]
    assert tab["train_level_counts"]["cat1"] == np.bincount(train_cat[:, 0], minlength=5).tolist()
    assert tab["train_level_counts"]["cat1"][3] == 0  # a declared level that never occurs
    assert tab["train_level_counts"]["cat2"] == np.bincount(train_cat[:, 1], minlength=2).tolist()
    assert tab["n_missing"] == {"cat1": 10, "cat2": 0}


def test_numeric_nan_train_median_and_count(fake, tmp_path):
    X = fake.X
    _, out = run_prep(tmp_path)
    tab = extra(out)["tabular"]
    a = X["a"].to_numpy()
    tr, va, te = (idx(out, s) for s in ("train", "val", "test"))
    median = float(np.nanmedian(a[tr]))
    imp = tab["imputation"]["a"]
    assert imp["train_median"] == pytest.approx(median, rel=1e-11)
    assert imp["n_imputed"] == {
        "train": int(np.isnan(a[tr]).sum()),
        "val": int(np.isnan(a[va]).sum()),
        "test": int(np.isnan(a[te]).sum()),
    }
    assert sum(imp["n_imputed"].values()) == 12
    assert tab["imputation"]["b"]["n_imputed"] == {"train": 0, "val": 0, "test": 0}
    # every NaN (also in val/test) was replaced by the TRAIN median, then z-scored like the rest
    filled = np.where(np.isnan(a), median, a)
    mean, std = filled[tr].mean(), filled[tr].std()  # ddof 0
    want = ((filled - mean) / (std + 1e-8)).astype(np.float32)
    got = scatter(out, "x")[:, 0]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    assert np.isfinite(scatter(out, "x")).all()


def test_an_all_nan_categorical_column_is_an_integrity_error_naming_it(monkeypatch, tmp_path):
    """No level is observed, so there is nothing to recode (was an IndexError)."""
    X, y = make_table()
    X["cat2"] = pd.Categorical([None] * len(X), categories=["x", "y"])
    f = FakeOpenML(X, y)
    monkeypatch.setattr(tabular, "fetch_openml", f)
    with pytest.raises(IntegrityError, match=r"column 'cat2'.*every value is NaN"):
        run_prep(tmp_path, replace(SPEC, md5_checksum=f.md5))


def test_an_all_nan_numeric_column_is_an_integrity_error_naming_it(monkeypatch, tmp_path):
    X, y = make_table()
    X["a"] = np.nan
    f = FakeOpenML(X, y)
    monkeypatch.setattr(tabular, "fetch_openml", f)
    with pytest.raises(IntegrityError, match=r"column 'a' is entirely NaN"):
        run_prep(tmp_path, replace(SPEC, md5_checksum=f.md5))


def test_stats_from_train_only(fake, tmp_path, monkeypatch):
    X = fake.X
    _, out = run_prep(tmp_path)
    x_train = npz(out, "train")["x"]
    assert x_train.dtype == np.float32 and x_train.shape == (144, 3)
    # train columns are z-scored (ddof 0) except the constant one, which is exactly 0
    np.testing.assert_allclose(x_train[:, [0, 1]].mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(x_train[:, [0, 1]].std(axis=0), 1, atol=1e-6)
    # val / test are transformed with the train mean/std, so they are NOT standardized themselves
    b = X["b"].to_numpy().astype(np.float64)
    tr = idx(out, "train")
    want_val = (b[idx(out, "val")] - b[tr].mean()) / (b[tr].std() + 1e-8)
    np.testing.assert_allclose(npz(out, "val")["x"][:, 1], want_val, atol=1e-6)
    assert abs(npz(out, "test")["x"][:, 1].mean()) > 1e-4
    # perturbing val/test rows cannot move a single train byte
    shifted = X.copy()
    held = np.sort(np.concatenate([idx(out, "val"), idx(out, "test")]))
    shifted.loc[held, "b"] += 1000
    shifted.loc[held, "a"] += 500.0
    shifted_fake = FakeOpenML(shifted, fake.y)
    monkeypatch.setattr(tabular, "fetch_openml", shifted_fake)
    shifted_spec = replace(SPEC, md5_checksum=shifted_fake.md5)  # a different file, pinned anew
    _, out2 = run_prep(tmp_path, spec=shifted_spec, name="q")
    assert (out2 / "train.npz").read_bytes() == (out / "train.npz").read_bytes()
    assert (out2 / "norm_stats.json").read_bytes() == (out / "norm_stats.json").read_bytes()
    assert (out2 / "val.npz").read_bytes() != (out / "val.npz").read_bytes()


@pytest.mark.parametrize(
    "field, value",
    [("name", "other"), ("version", 4), ("rows", N + 1), ("numeric", 2), ("categorical", 1),
     ("classes", 4), ("file_id", "999"), ("md5_checksum", "0" * 32)],
)  # fmt: skip
def test_openml_shape_mismatch_aborts(fake, tmp_path, field, value):
    bad = replace(SPEC, **{field: value})
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(IntegrityError, match=field):
        tabular.fetch_tab(bad, raw)
    # prep re-checks (a raw dir from another version of the spec), and writes nothing
    ok_raw, _ = run_prep(tmp_path, name="ok")
    out = tmp_path / "bad_out"
    out.mkdir()
    with pytest.raises(IntegrityError, match=field):
        tabular.prepare_tab(ok_raw, out, bad)
    assert list(out.iterdir()) == []


def test_pinned_split_counts_abort_before_any_write(fake, tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    tabular.fetch_tab(SPEC, raw)
    with pytest.raises(IntegrityError, match="split"):
        tabular.prepare_tab(raw, out, replace(SPEC, splits=(145, 15, 40)))
    assert list(out.iterdir()) == []
    # the sizes are the integer round_half_up ones: 40 test, 16 val, 144 train
    tabular.prepare_tab(raw, out, SPEC)
    assert [idx(out, s).size for s in ("train", "val", "test")] == [144, 16, 40]


# ------------------------------------------------------------------ labels, constants, ALOI


def test_label_map_is_numeric_sorted_and_stratifies_on_the_dense_ints(fake, tmp_path):
    _, out = run_prep(tmp_path)
    assert extra(out)["label_map"] == {"2": 0, "7": 1, "10": 2}  # not lexicographic
    y = scatter(out, "y")
    raw = fake.y.astype(str).map({"2": 0, "7": 1, "10": 2}).to_numpy()
    assert (y == raw).all()
    # the partition is the one tabular_split gives for the dense int64 labels
    tr, va, te = tabular_split(raw.astype(np.int64))
    assert (idx(out, "train") == tr).all() and (idx(out, "val") == va).all()
    assert (idx(out, "test") == te).all()


def test_train_label_map_hardens_val_test_subset():
    ok = tabular.train_label_map(["a", "b"], ["a"], ["b"])
    assert ok == {"a": 0, "b": 1}
    with pytest.raises(IntegrityError, match="not in train"):
        tabular.train_label_map(["a", "b"], ["a"], ["c"])
    with pytest.raises(IntegrityError, match="not in train"):
        tabular.train_label_map(["1", "2"], ["3"], ["1"])


def test_constant_numeric_column_is_exactly_zero_everywhere(fake, tmp_path):
    _, out = run_prep(tmp_path)
    x = scatter(out, "x")
    assert (x[:, 2] == 0).all()
    stats = json.loads((out / "norm_stats.json").read_text())
    assert stats["columns"]["c"]["constant"] is True
    assert stats["columns"]["a"]["constant"] is False
    assert stats["ddof"] == 0 and stats["epsilon"] == 1e-8


def test_outputs_have_the_registry_shape(fake, tmp_path):
    _, out = run_prep(tmp_path)
    for s, n in (("train", 144), ("val", 16), ("test", 40)):
        a = npz(out, s)
        assert a["x"].shape == (n, 3) and a["x"].dtype == np.float32
        assert a["cat"].shape == (n, 2) and a["cat"].dtype == np.int64
        assert a["y"].dtype == np.int64 and a["y"].shape == (n,)
    assert json.loads((out / "observed_counts.json").read_text()) == SPEC.published_counts()
    assert extra(out)["tabular"]["numeric_columns"] == ["a", "b", "c"]
    assert extra(out)["tabular"]["openml"]["licence"] == "Public"


def test_no_categorical_columns_gives_an_empty_cat_array(monkeypatch, tmp_path):
    X, y = make_table()
    X = X.drop(columns=["cat1", "cat2"])
    CALLS.clear()
    f = FakeOpenML(X, y)
    monkeypatch.setattr(tabular, "fetch_openml", f)
    spec = replace(SPEC, numeric=3, categorical=0, md5_checksum=f.md5)
    _, out = run_prep(tmp_path, spec=spec)
    assert npz(out, "train")["cat"].shape == (144, 0)
    assert extra(out)["tabular"]["categorical_columns"] == []
    assert extra(out)["tabular"]["levels"] == {}


@pytest.fixture
def sklearn_sparse_bug(monkeypatch):
    """Make sklearn 1.9.1's ``np.empty`` hole deterministic: cells a sparse ARFF does not store
    (value 0) come back as denormal garbage, as the first real ALOI fetch showed."""
    from sklearn.datasets import _arff_parser

    original = _arff_parser._sparse_data_to_array

    def buggy(arff_data, include_columns):
        y = original(arff_data, include_columns)
        y[y == 0] = np.random.default_rng(0).choice([6.9e-310, 4.5e-315, 5e-324], (y == 0).sum())
        return y

    monkeypatch.setattr(_arff_parser, "_sparse_data_to_array", buggy)


def aloi_fake(monkeypatch, y, n=200, d=4, classes=5):
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, d)).astype(np.float32), columns=list("abcd"))
    X.iloc[:, 1] = 0.0  # a sparse ARFF has many zeros
    CALLS.clear()
    f = FakeOpenML(X, y, name="aloi", version="1", sparse=True)
    monkeypatch.setattr(tabular, "fetch_openml", f)
    return replace(
        SPEC, slug="fakealoi", data_id=1592, name="aloi", version=1, numeric=d, categorical=0,
        classes=classes, sparse=True, splits=(144, 16, 40), md5_checksum=f.md5,
    )  # fmt: skip


def test_aloi_uses_the_pinned_call_and_label_rule(monkeypatch, tmp_path, sklearn_sparse_bug):
    # 5 classes, integral floats 0..4; class 0 is not stored in a sparse ARFF, and sklearn 1.9.1
    # returns uninitialised memory for those rows (03 §2.3, ALOI target repair), which the loader
    # must repair from the ARFF file
    y = np.tile(np.arange(0, 5), 40).astype(np.float64)
    spec = aloi_fake(monkeypatch, y)
    raw, out = run_prep(tmp_path, spec=spec)
    first = CALLS[0]
    assert first["data_id"] == 1592 and first["as_frame"] is False
    assert first["parser"] == "liac-arff" and first["data_home"] == raw
    x = scatter(out, "x")
    assert x.dtype == np.float32
    yy = scatter(out, "y")
    assert yy.dtype == np.int64 and sorted(set(yy)) == [0, 1, 2, 3, 4]
    assert (yy == y.astype(np.int64)).all()  # rank in np.unique = ascending numeric


def test_aloi_target_disagreement_with_the_arff_file_aborts(
    monkeypatch, tmp_path, sklearn_sparse_bug
):
    y = np.tile(np.arange(0, 5), 40).astype(np.float64)
    spec = aloi_fake(monkeypatch, y)
    real = tabular._sparse_target

    def corrupted(*a, **k):
        t = real(*a, **k)
        t[np.flatnonzero(t)[0]] += 1  # a stored cell on which sklearn's y and the file differ
        return t

    monkeypatch.setattr(tabular, "_sparse_target", corrupted)
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(IntegrityError, match="disagrees"):
        tabular.fetch_tab(spec, raw)


def test_aloi_non_integral_labels_abort(monkeypatch, tmp_path):
    y = np.tile(np.arange(1, 6), 40).astype(np.float64)
    y[3] = 2.5
    spec = aloi_fake(monkeypatch, y)
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(IntegrityError, match="integer"):
        tabular.fetch_tab(spec, raw)


def test_aloi_wrong_class_count_aborts(monkeypatch, tmp_path):
    y = np.tile(np.arange(1, 5), 50).astype(np.float64)  # 4 classes, 5 expected
    spec = aloi_fake(monkeypatch, y)
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(IntegrityError, match="classes"):
        tabular.fetch_tab(spec, raw)


def test_non_aloi_uses_the_pandas_parser_into_the_raw_dir(fake, tmp_path):
    raw, _ = run_prep(tmp_path)
    assert CALLS and all(c["as_frame"] is True and c["parser"] == "pandas" for c in CALLS)
    assert all(c["data_home"] == raw and c["data_id"] == 999 for c in CALLS)


def _rewrite_gz(path: Path, edit) -> None:
    """Decompress, apply ``edit(bytes) -> bytes``, recompress at another level (new bytes)."""
    path.chmod(0o644)
    path.write_bytes(gzip.compress(edit(gzip.decompress(path.read_bytes())), compresslevel=1))


def _cache(raw: Path, rel: str) -> Path:
    return raw / "openml" / "openml.org" / rel


def test_declared_category_order_is_not_sklearns_sorted_observed_order(fake, tmp_path):
    """Through sklearn's real ARFF parser: the frame hands back ['a', 'm', 'z'] (sorted, observed
    only), the record declares [z, m, a, unused]; 03 R6 pins the declared one."""
    raw, out = run_prep(tmp_path)
    frame = real_fetch_openml(data_id=999, as_frame=True, parser="pandas", data_home=str(raw)).data
    assert list(frame["cat1"].cat.categories) == ["a", "m", "z"]  # what sklearn gives
    assert extra(out)["tabular"]["levels"]["cat1"] == ["z", "m", "a", "unused", "__missing__"]
    # codes are the declared indices: 'z' = 0 (not 2), 'a' = 2 (not 0)
    cat = scatter(out, "cat")[:, 0]
    by_level = {lv: set(cat[(fake.X["cat1"] == lv).to_numpy()]) for lv in ("z", "m", "a")}
    assert by_level == {"z": {0}, "m": {1}, "a": {2}}


def test_undeclared_level_aborts(monkeypatch, tmp_path):
    X, y = make_table()
    f = FakeOpenML(X, y, levels={"cat1": ["z", "m"]})  # the record forgets 'a' and 'unused'
    monkeypatch.setattr(tabular, "fetch_openml", f)
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(IntegrityError, match="does not declare"):
        tabular.fetch_tab(replace(SPEC, md5_checksum=f.md5), raw)


def test_target_attribute_must_be_class(monkeypatch, tmp_path):
    X, y = make_table()
    f = FakeOpenML(X, y, default_target_attribute="b")
    monkeypatch.setattr(tabular, "fetch_openml", f)
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(IntegrityError, match="default_target_attribute"):
        tabular.fetch_tab(replace(SPEC, md5_checksum=f.md5), raw)


def test_raw_digest_covers_the_data_and_only_the_data_defining_metadata(fake, tmp_path):
    import time

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    tabular.fetch_tab(SPEC, a)
    time.sleep(1.1)  # the cache's gzip headers carry the write time
    tabular.fetch_tab(SPEC, b)
    base = tabular.raw_digest_tab(SPEC, a)
    assert set(base) == {"arff_decompressed_sha256", "metadata_projection_sha256"}
    assert tabular.raw_digest_tab(SPEC, b) == base  # independent downloads agree
    # upstream edits that leave the data alone: description text, tags, qualities, recompression
    desc, qual = (
        _cache(a, "api/v1/json/data/999.gz"),
        _cache(a, "api/v1/json/data/qualities/999.gz"),
    )

    def edit_description(raw: bytes) -> bytes:
        d = json.loads(raw)
        d["data_set_description"].update(description="rewritten", tag=["new_tag"], status="x")
        return json.dumps(d, indent=2).encode()

    _rewrite_gz(desc, edit_description)
    _rewrite_gz(qual, lambda raw: raw.replace(b"200", b"201"))
    arff = next(a.rglob("download/12345/*.gz"))
    _rewrite_gz(arff, lambda raw: raw)  # same content, different compressed bytes
    assert tabular.raw_digest_tab(SPEC, a) == base


def test_raw_digest_changes_with_the_arff_or_the_declared_order_or_the_pins(fake, tmp_path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    tabular.fetch_tab(SPEC, base_dir)
    base = tabular.raw_digest_tab(SPEC, base_dir)

    def variant(name, rel, edit):
        d = tmp_path / name
        d.mkdir()
        tabular.fetch_tab(SPEC, d)
        target = next(d.rglob("download/12345/*.gz")) if rel == "arff" else _cache(d, rel)
        _rewrite_gz(target, edit)
        return tabular.raw_digest_tab(SPEC, d)

    one_cell = variant(
        "cell", "arff", lambda r: r.replace(b"@DATA\n", b"@DATA\n1.0,z,0,5.0,x,2\n", 1)
    )
    assert one_cell["arff_decompressed_sha256"] != base["arff_decompressed_sha256"]
    assert one_cell["metadata_projection_sha256"] == base["metadata_projection_sha256"]

    def reorder(raw: bytes) -> bytes:
        d = json.loads(raw)
        for f in d["data_features"]["feature"]:
            if f["name"] == "cat1":
                f["nominal_value"] = list(reversed(f["nominal_value"]))
        return json.dumps(d).encode()

    order = variant("order", "api/v1/json/data/features/999.gz", reorder)
    assert order["arff_decompressed_sha256"] == base["arff_decompressed_sha256"]
    assert order["metadata_projection_sha256"] != base["metadata_projection_sha256"]

    def new_md5(raw: bytes) -> bytes:
        d = json.loads(raw)
        d["data_set_description"]["md5_checksum"] = "0" * 32
        return json.dumps(d).encode()

    pin = variant("md5", "api/v1/json/data/999.gz", new_md5)
    assert pin["metadata_projection_sha256"] != base["metadata_projection_sha256"]


def test_raw_digest_covers_the_row_identifier_flag_and_the_file_format(fake, tmp_path):
    """Both change how the ARFF's columns are read without changing a byte of the ARFF."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    tabular.fetch_tab(SPEC, base_dir)
    base = tabular.raw_digest_tab(SPEC, base_dir)

    def variant(name, rel, edit):
        d = tmp_path / name
        d.mkdir()
        tabular.fetch_tab(SPEC, d)
        _rewrite_gz(_cache(d, rel), edit)
        return tabular.raw_digest_tab(SPEC, d)

    def row_identifier(raw: bytes) -> bytes:
        d = json.loads(raw)
        d["data_features"]["feature"][2]["is_row_identifier"] = "true"
        return json.dumps(d).encode()

    def file_format(raw: bytes) -> bytes:
        d = json.loads(raw)
        d["data_set_description"]["format"] = "Sparse_ARFF"
        return json.dumps(d).encode()

    for name, rel, edit in (
        ("rowid", "api/v1/json/data/features/999.gz", row_identifier),
        ("format", "api/v1/json/data/999.gz", file_format),
    ):
        changed = variant(name, rel, edit)
        assert changed["arff_decompressed_sha256"] == base["arff_decompressed_sha256"], name
        assert changed["metadata_projection_sha256"] != base["metadata_projection_sha256"], name


def test_missing_data_file_raises_from_the_digest(fake, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    tabular.fetch_tab(SPEC, raw)
    next(raw.rglob("download/12345/*.gz")).unlink()
    with pytest.raises(IntegrityError, match="data file"):
        tabular.raw_digest_tab(SPEC, raw)


# ------------------------------------------------------------------ through the registry


def _prep_fake(raw_dir: Path, out_dir: Path) -> None:
    tabular.prepare_tab(raw_dir, out_dir, SPEC)


def _entry(spec=SPEC) -> DatasetEntry:
    return DatasetEntry(
        slug=spec.slug, domain="tab", role="fixture", fetch=partial(tabular.fetch_tab, spec),
        raw_digest=partial(tabular.raw_digest_tab, spec), prep=_prep_fake, published_counts=spec.published_counts(),
        prep_config=spec.config(),
        meta={"name": spec.name, "source_url": "file://fixture", "license_note": "none",
              "loader": "fake", "slot": "TAB-X"},
    )  # fmt: skip


def test_tabular_through_the_registry(fake, data_root):
    entry = registry.register(_entry())
    build_processed("faketab", data_root)
    verify("faketab", data_root)
    rebuild_check("faketab", data_root)  # prep reads the read-only raw cache without writing
    m = read_manifest("faketab", data_root)
    assert m["split_counts"] == {"train": 144, "val": 16, "test": 40}
    assert m["label_map"] == {"2": 0, "7": 1, "10": 2}
    assert m["tabular"]["levels"]["cat1"][-1] == "__missing__"
    assert set(m["raw_sha256"]) == {"arff_decompressed_sha256", "metadata_projection_sha256"}
    x, y = load_split("faketab", "train", data_root)
    assert x.dtype == np.float32 and x.shape == (144, 3) and y.dtype == np.int64
    raw = registry.raw_dir(entry, data_root)
    assert not any(p.stat().st_mode & 0o222 for p in raw.rglob("*"))
    # sklearn only ever touched the raw dir (or the registry's partial dir next to it)
    assert all(c["data_home"] == raw or c["data_home"].parent == raw.parent for c in CALLS)
    arrays = load_arrays("faketab", "train", data_root)
    assert sorted(arrays) == ["cat", "x", "y"] and arrays["cat"].dtype == np.int64


def test_upstream_metadata_edit_is_not_an_integrity_failure_but_a_data_edit_is(fake, data_root):
    entry = registry.register(_entry())
    build_processed("faketab", data_root)
    raw = registry.raw_dir(entry, data_root)
    _rewrite_gz(
        _cache(raw, "api/v1/json/data/999.gz"),
        lambda r: r.replace(b"a description OpenML may edit", b"a new description"),
    )
    _rewrite_gz(_cache(raw, "api/v1/json/data/qualities/999.gz"), lambda r: r + b" ")
    verify("faketab", data_root)  # check 1 still passes
    rebuild_check("faketab", data_root)
    _rewrite_gz(next(raw.rglob("download/12345/*.gz")), lambda r: r + b"1,z,0,5.0,x,2\n")
    with pytest.raises(IntegrityError, match="check 1"):
        verify("faketab", data_root)


def test_check_4_covers_the_cat_block(fake, data_root):
    registry.register(_entry())
    build_processed("faketab", data_root)
    m = read_manifest("faketab", data_root)
    path = registry.processed_dir("faketab", m["prep_version"], data_root) / "train.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    from jepa_mu.data.io import write_npz

    def tamper(**changes):
        for p in (path,):
            p.chmod(0o644)
        write_npz(path, **{**arrays, **changes})
        # re-pin the file hash so only check 4 can object
        m["processed_sha256"]["train.npz"] = registry.sha256_file(path)
        registry._write_manifest("faketab", data_root, m)

    cat = arrays["cat"].copy()
    cat[0, 0] = 99  # a code outside [0, 5)
    tamper(cat=cat)
    with pytest.raises(IntegrityError, match="code outside"):
        verify("faketab", data_root)
    cat = arrays["cat"].copy()
    cat[0, 1] = 1 - cat[0, 1]  # in range, but the train level counts no longer match
    tamper(cat=cat)
    with pytest.raises(IntegrityError, match="level counts"):
        verify("faketab", data_root)
    tamper(cat=arrays["cat"].astype(np.int32))
    with pytest.raises(IntegrityError, match="int64"):
        verify("faketab", data_root)
    tamper(cat=arrays["cat"][:, :1])
    with pytest.raises(IntegrityError, match="columns"):
        verify("faketab", data_root)


def _rewrite_processed(data_root: Path, split: str, drop=(), manifest_edit=None, **changes):
    """Rewrite one processed npz (and re-pin its hash) so that only check 4 can object."""
    from jepa_mu.data.io import write_npz

    m = read_manifest("faketab", data_root)
    path = registry.processed_dir("faketab", m["prep_version"], data_root) / f"{split}.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k not in drop}
    path.chmod(0o644)
    write_npz(path, **{**arrays, **changes})
    m["processed_sha256"][f"{split}.npz"] = registry.sha256_file(path)
    if manifest_edit:
        manifest_edit(m["tabular"])
    registry._write_manifest("faketab", data_root, m)


def test_cat_is_required_when_the_schema_lists_categorical_columns(fake, data_root):
    registry.register(_entry())
    build_processed("faketab", data_root)
    _rewrite_processed(data_root, "val", drop=("cat",))
    with pytest.raises(IntegrityError, match=r"check 4.*val\.npz.*'cat'"):
        verify("faketab", data_root)
    with pytest.raises(IntegrityError, match=r"load_arrays.*val\.npz.*'cat'"):
        load_arrays("faketab", "val", data_root)
    load_arrays("faketab", "train", data_root)  # the untouched split still loads


def test_cat_may_be_absent_when_the_schema_lists_no_categorical_columns(monkeypatch, data_root):
    X, y = make_table()
    X = X.drop(columns=["cat1", "cat2"])
    f = FakeOpenML(X, y)
    monkeypatch.setattr(tabular, "fetch_openml", f)
    spec = replace(SPEC, md5_checksum=f.md5, numeric=3, categorical=0)

    def prep_no_cat(raw_dir: Path, out_dir: Path) -> None:
        tabular.prepare_tab(raw_dir, out_dir, spec)

    registry.register(replace(_entry(spec), prep=prep_no_cat))
    build_processed("faketab", data_root)
    _rewrite_processed(data_root, "train", drop=("cat",))
    verify("faketab", data_root)
    assert sorted(load_arrays("faketab", "train", data_root)) == ["x", "y"]


def _drop(key, col=None):
    def edit(tab):
        if col is None:
            del tab[key]
        else:
            del tab[key][col]

    return edit


@pytest.mark.parametrize(
    "edit, what",
    [
        (_drop("categorical_columns"), "categorical_columns"),
        (_drop("levels"), "levels"),
        (_drop("levels", "cat1"), "levels.*cat1"),
        (_drop("train_level_counts"), "train_level_counts"),
        (_drop("train_level_counts", "cat2"), "train_level_counts.*cat2"),
        (lambda tab: tab.update(levels=[]), "levels"),
    ],
    ids=["no-columns", "no-levels", "level-missing", "no-counts", "count-missing", "levels-list"],
)
def test_a_malformed_tabular_schema_is_an_integrity_error_not_a_key_error(
    fake, data_root, edit, what
):
    registry.register(_entry())
    build_processed("faketab", data_root)
    _rewrite_processed(data_root, "train", manifest_edit=edit)  # train: the counts are checked
    with pytest.raises(IntegrityError, match=rf"check 4.*tabular.*{what}"):
        verify("faketab", data_root)


def test_mismatching_download_installs_nothing(monkeypatch, data_root):
    X, y = make_table()
    wrong = FakeOpenML(X, y, name="wrong")
    monkeypatch.setattr(tabular, "fetch_openml", wrong)
    registry.register(_entry())
    with pytest.raises(IntegrityError, match="name"):
        build_processed("faketab", data_root)
    assert not (data_root / "raw" / "faketab").exists()
    assert not (data_root / "processed").exists()


def test_editing_tabular_or_ts_common_reversions_the_tabular_rows(monkeypatch):
    """The label map comes from ts_common and everything else from tabular.py itself."""
    assert "jepa_mu.data.ts_common" in registry.HELPER_MODULES
    original = registry._module_source
    before = {e.slug: registry.prep_version(e) for e in tabular.ENTRIES}
    assert len(set(before.values())) == len(before)  # one version per row
    for module in ("jepa_mu.data.tabular", "jepa_mu.data.ts_common"):
        monkeypatch.setattr(
            registry, "_module_source", lambda n, m=module: original(n) + ("#x" if n == m else "")
        )
        after = {e.slug: registry.prep_version(e) for e in tabular.ENTRIES}
        assert all(after[s] != before[s] for s in before), module
    monkeypatch.undo()
    # a pin (file_id / md5) is part of the row's config, so re-pinning also re-versions
    spec = replace(tabular.POOL["adult"][0], md5_checksum="0" * 32)
    entry = replace(tabular.ENTRIES[0], prep_config=spec.config())
    assert registry.prep_version(entry) != before["adult"]


# ------------------------------------------------------------------ CIFAR-100 fixture

C_SPEC = cifar.CifarSpec(slug="fakecifar", train=2000, test=500, classes=100)


def make_cifar_dir(root: Path, seed=0, spec=C_SPEC) -> Path:
    """``<root>/cifar-100-python/{train,test,meta}`` pickles in the official layout."""
    rng = np.random.default_rng(seed)
    d = root / "cifar-100-python"
    d.mkdir(parents=True)
    for name, n in (("train", spec.train), ("test", spec.test)):
        labels = rng.permutation(np.repeat(np.arange(spec.classes), n // spec.classes))
        # make the channels differ in mean and spread so a per-channel statistic is visible
        data = np.empty((n, 3, 1024), dtype=np.uint8)
        for c, (mu, sd) in enumerate(((60, 20), (120, 35), (180, 50))):
            data[:, c] = np.clip(rng.normal(mu, sd, (n, 1024)), 0, 255).astype(np.uint8)
        doc = {
            b"filenames": [f"{i}.png".encode() for i in range(n)],
            b"batch_label": b"training batch 1 of 1",
            b"fine_labels": labels.tolist(),
            b"coarse_labels": (labels // 5).tolist(),
            b"data": data.reshape(n, 3072),
        }
        (d / name).write_bytes(pickle.dumps(doc, protocol=2))
    meta = {
        b"fine_label_names": [f"class{i:02d}".encode() for i in range(spec.classes)],
        b"coarse_label_names": [f"super{i:02d}".encode() for i in range(spec.classes // 5)],
    }
    (d / "meta").write_bytes(pickle.dumps(meta, protocol=2))
    (d / "file.txt~").write_bytes(b"")
    return d


def make_cifar_tar(path: Path, src: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        tf.add(src, arcname=src.name)
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def cifar_raw(tmp_path) -> Path:
    root = tmp_path / "src"
    make_cifar_dir(root)
    return root


def run_cifar(raw: Path, tmp_path: Path, spec=C_SPEC, name="c") -> Path:
    out = tmp_path / name
    out.mkdir()
    cifar.prepare_cifar(raw, out, spec)
    return out


def test_cifar_channel_stats_train_only(cifar_raw, tmp_path):
    out = run_cifar(cifar_raw, tmp_path)
    xs = {s: npz(out, s)["x"] for s in ("train", "val", "test")}
    assert xs["train"].shape == (1800, 3, 32, 32) and xs["train"].dtype == np.float32
    # train is ~N(0, 1) per channel ...
    np.testing.assert_allclose(xs["train"].mean(axis=(0, 2, 3)), 0, atol=1e-4)
    np.testing.assert_allclose(xs["train"].std(axis=(0, 2, 3)), 1, atol=1e-4)
    # ... and val / test were transformed with the TRAIN mean / std (ddof 0), nothing of their own
    with open(cifar_raw / "cifar-100-python" / "train", "rb") as f:
        doc = pickle.load(f, encoding="bytes")
    raw = doc[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0
    tr = idx(out, "train")
    mean = raw[tr].mean(axis=(0, 2, 3))
    std = raw[tr].std(axis=(0, 2, 3))
    va = idx(out, "val")
    want = (raw[va] - mean[None, :, None, None]) / (std[None, :, None, None] + 1e-8)
    np.testing.assert_allclose(xs["val"], want, atol=2e-5)
    assert np.abs(xs["val"].mean(axis=(0, 2, 3))).max() > 1e-4  # not self-normalized
    stats = json.loads((out / "norm_stats.json").read_text())
    assert stats["mean"] == pytest.approx(mean.tolist(), rel=1e-10)
    assert stats["std"] == pytest.approx(std.tolist(), rel=1e-10)
    assert stats["ddof"] == 0 and stats["epsilon"] == 1e-8 and stats["scale"] == 255
    # changing the held-out rows cannot move the train bytes: the stats exclude val and test
    doc2 = dict(doc)
    d2 = doc[b"data"].copy()
    d2[va] = 255 - d2[va]
    doc2[b"data"] = d2
    raw2 = tmp_path / "src2"
    make_cifar_dir(raw2)
    (raw2 / "cifar-100-python" / "train").write_bytes(pickle.dumps(doc2, protocol=2))
    out2 = run_cifar(raw2, tmp_path, name="c2")
    assert (out2 / "train.npz").read_bytes() == (out / "train.npz").read_bytes()
    assert (out2 / "test.npz").read_bytes() == (out / "test.npz").read_bytes()
    assert (out2 / "val.npz").read_bytes() != (out / "val.npz").read_bytes()


def test_cifar_val_stratified_from_train_and_official_test_kept(cifar_raw, tmp_path):
    out = run_cifar(cifar_raw, tmp_path)
    tr, va, te = (idx(out, s) for s in ("train", "val", "test"))
    assert (tr.size, va.size, te.size) == (1800, 200, 500)  # val = rhu(0.1 * 2000)
    assert np.array_equal(te, np.arange(2000, 2500))  # the official test, after the 2000 train rows
    assert np.intersect1d(tr, va).size == 0 and np.union1d(tr, va).max() == 1999
    yv = npz(out, "val")["y"]
    assert (np.bincount(yv, minlength=100) == 2).all()  # stratified: 2 of each class
    assert (np.bincount(npz(out, "train")["y"], minlength=100) == 18).all()
    # fine labels, dense 0..99 as published
    assert extra(out)["label_map"] == {str(i): i for i in range(100)}
    assert extra(out)["label_names"][3] == "class03"


def test_cifar_real_spec_counts_are_45000_5000_10000():
    spec = cifar.SPEC
    assert (spec.train, spec.test, spec.classes) == (50000, 10000, 100)
    assert spec.splits == (45000, 5000, 10000)
    from jepa_mu.data.splits import holdout

    y = np.repeat(np.arange(100), 500)
    rest, held = holdout(y, 0.1, seed=0)
    assert (rest.size, held.size) == (45000, 5000)
    assert (np.bincount(y[held], minlength=100) == 50).all()


def test_cifar_count_mismatch_aborts_before_any_write(cifar_raw, tmp_path):
    out = tmp_path / "bad"
    out.mkdir()
    with pytest.raises(IntegrityError, match="train"):
        cifar.prepare_cifar(cifar_raw, out, replace(C_SPEC, train=2100))
    with pytest.raises(IntegrityError, match="classes"):
        cifar.prepare_cifar(cifar_raw, out, replace(C_SPEC, classes=50))
    assert list(out.iterdir()) == []


def test_cifar_fetch_downloads_pins_and_extracts(cifar_raw, tmp_path):
    tar = make_cifar_tar(
        tmp_path / "srv" / "cifar-100-python.tar.gz", cifar_raw / "cifar-100-python"
    )
    partial = tmp_path / "data" / "raw" / "cifar100" / ".fake.partial"
    partial.mkdir(parents=True)
    cifar.fetch_cifar(partial, url=tar.as_uri(), sha256=sha(tar))
    got = sorted(p.relative_to(partial).as_posix() for p in partial.rglob("*") if p.is_file())
    assert got == [
        "cifar-100-python/file.txt~", "cifar-100-python/meta", "cifar-100-python/test",
        "cifar-100-python/train",
    ]  # fmt: skip
    cached = tmp_path / "data" / "downloads" / "cifar-100-python.tar.gz"
    assert cached.read_bytes() == tar.read_bytes()  # the tarball stays outside the raw dir


def test_cifar_fetch_rejects_a_tarball_with_the_wrong_sha256(cifar_raw, tmp_path):
    tar = make_cifar_tar(
        tmp_path / "srv" / "cifar-100-python.tar.gz", cifar_raw / "cifar-100-python"
    )
    partial = tmp_path / "data" / "raw" / "cifar100" / ".fake.partial"
    partial.mkdir(parents=True)
    with pytest.raises(IntegrityError, match="sha256"):
        cifar.fetch_cifar(partial, url=tar.as_uri(), sha256="0" * 64)
    assert not any(p.is_file() for p in partial.rglob("*"))
    assert list((tmp_path / "data" / "downloads").iterdir()) == []  # no corrupt cache left


def test_cifar_fetch_rejects_unsafe_or_unexpected_members(tmp_path):
    for bad in ("../evil", "cifar-100-python/extra"):
        tar = tmp_path / "srv" / f"{abs(hash(bad))}.tar.gz"
        tar.parent.mkdir(exist_ok=True)
        with tarfile.open(tar, "w:gz") as tf:
            info = tarfile.TarInfo(bad)
            info.size = 3
            tf.addfile(info, io.BytesIO(b"abc"))
        partial = tmp_path / f"data{abs(hash(bad))}" / "raw" / "cifar100" / ".p"
        partial.mkdir(parents=True)
        with pytest.raises(IntegrityError, match="unexpected|unsafe"):
            cifar.fetch_cifar(partial, url=tar.as_uri(), sha256=sha(tar))
        assert not any(p.is_file() for p in partial.rglob("*"))


def _prep_cifar_fake(raw_dir: Path, out_dir: Path) -> None:
    cifar.prepare_cifar(raw_dir, out_dir, C_SPEC)


def test_cifar_through_the_registry(cifar_raw, tmp_path, data_root):
    tar = make_cifar_tar(
        tmp_path / "srv" / "cifar-100-python.tar.gz", cifar_raw / "cifar-100-python"
    )
    entry = registry.register(
        DatasetEntry(
            slug="fakecifar", domain="anchor", role="fixture",
            fetch=partial(cifar.fetch_cifar, url=tar.as_uri(), sha256=sha(tar)),
            prep=_prep_cifar_fake, published_counts=C_SPEC.published_counts(),
            prep_config=C_SPEC.config(),
            meta={"name": "fake", "source_url": "file://fixture", "license_note": "none",
                  "loader": "tarfile+pickle", "slot": "Anchor"},
        )
    )  # fmt: skip
    build_processed("fakecifar", data_root)
    verify("fakecifar", data_root)
    rebuild_check("fakecifar", data_root)
    m = read_manifest("fakecifar", data_root)
    assert m["split_counts"] == {"train": 1800, "val": 200, "test": 500}
    assert sorted(m["raw_sha256"]) == [
        "cifar-100-python/file.txt~", "cifar-100-python/meta", "cifar-100-python/test",
        "cifar-100-python/train",
    ]  # fmt: skip
    x, y = load_split("fakecifar", "val", data_root)
    assert x.shape == (200, 3, 32, 32) and x.dtype == np.float32 and y.dtype == np.int64
    assert registry.raw_dir(entry, data_root) == data_root / "raw" / "fakecifar"
