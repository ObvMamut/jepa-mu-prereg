"""OpenML tabular pool rows: adult, helena, jannis (primaries), higgs, aloi (alternates).

Spec: 03 §1b (pool, rules R6 and R7), §2.3 (sources and splits), §3.3 (preprocessing). This
module is both the pool declaration and the whole preprocessing, because the five rows differ only
in their counts. Each ``prep_*`` is a separate function so that ``prep_version`` hashes a distinct
function per dataset; all of them share this module's source, so any edit here re-versions all five.
It calls ``ts_common.label_map`` (numeric-aware label order), which is already in
``registry.HELPER_MODULES``, so no new helper module is needed.

The data path, in order (nothing is written to ``out_dir`` before step 3 passes)::

    fetch_openml(data_id, data_home=<raw dir>)   one raw dir per dataset; sklearn's cache layout
      -> 1. verify name, version, rows, numeric, categorical, classes against 03 §1b / §2.3
      -> 2. two-stage stratified split on the dense int64 labels (random_state = 0)
      -> 3. assert the pinned counts (Adult 35,167 / 3,907 / 9,768), then and only then write
      -> numeric: NaN -> TRAIN median; z-score with TRAIN mean/std (ddof 0)
      -> categorical: integer codes; NaN -> its own level ``__missing__``

ALOI is the one row whose target needs repair: sklearn 1.9.1 returns uninitialised memory for the
rows of the class whose numeric value is 0 (a sparse ARFF does not store zeros), so the target is
read from the cached ARFF instead (``_sparse_target``; 03 §2.3, ALOI target repair); the pinned
label rule then runs.

Raw integrity. All of sklearn's cache files live under ``data_home`` = the raw dir, which the
registry makes read-only; ``prep`` re-opens the same cache read-only (everything it needs is
already there, so sklearn never writes). But the cache mixes data with OpenML metadata that the
publisher may edit without changing a data byte (description text, tags, status, recomputed
qualities), and the ``.gz`` bytes depend on the compressor. Hashing every file would turn such
noise into a forced alternate-slot event on a fresh checkout, so these entries carry a
``raw_digest`` hook (``raw_digest_tab``, registry check 1 uses it instead of the per-file map):

    arff_decompressed_sha256   sha256 of the DECOMPRESSED ARFF (compressor-independent)
    metadata_projection_sha256 sha256 of the canonical JSON of the data-defining metadata only:
        description {name, version, format, file_id, md5_checksum, default_target_attribute,
                     ignore_attribute, row_id_attribute}
        per feature {index, name, data_type, is_target, is_ignore, is_row_identifier,
                     nominal_value}
        (the declared category order is in ``nominal_value``, so it is pinned by this digest)

Qualities are not in the digest. ``(file_id, md5_checksum)`` are pinned per row in ``TabSpec`` and
asserted at fetch, so the data file itself is pinned independently of the hook.

Processed files (the registry contract plus the tabular extras):

    train.npz val.npz test.npz
        x    (n, Fn) float32   the numeric block ("num"), z-scored, in frame order
        cat  (n, Fc) int64     the categorical codes, in frame order (Fc may be 0: shape (n, 0))
        y    (n,)    int64     dense class index (see ``label_map`` below)
    splits/*.json        sorted indices into the full dataset, in OpenML row order
    norm_stats.json      per numeric column: mean, std, median, constant (train statistics)
    manifest_extra.json  ``label_map`` and the ``tabular`` object, which Task 4 (tokenizer) reads

``manifest["label_map"]`` maps the label string to its dense index: numeric order when every
label parses as a number (so "2" < "10"), else lexicographic. It is built from the TRAIN labels;
every val/test label must occur in train (else ``IntegrityError``), and the stratified split
itself receives the dense int64 labels, so the partition does not depend on how strings sort
(03 §2.3 pins this for ALOI, Flag 18; the same rule is applied to the other four).

``manifest["tabular"]`` schema (version 1), the contract Task 4 builds against::

    "schema_version":     1
    "numeric_columns":    [name, ...]       column order of ``x``
    "categorical_columns": [name, ...]      column order of ``cat``
    "levels":             {col: [str, ...]} the level strings in CODE ORDER: ``levels[col][k]``
                          is the string of code ``k``. Order = the order the OpenML record DECLARES
                          the categories (``nominal_value`` of the features record; 03 R6), NOT the
                          order pandas/sklearn return (sorted, observed levels only), with
                          ``"__missing__"`` appended last, and only for a column that has at
                          least one NaN anywhere in the dataset (Adult: workclass, occupation,
                          native-country). A declared level that never occurs keeps its code.
    "train_level_counts": {col: [int, ...]} TRAIN-split count of each code, same order and length
                          as ``levels[col]`` (zeros included, so a declared-but-absent level shows 0)
    "n_missing":          {col: int}        NaN cells per categorical column, all splits
    "imputation":         {num_col: {"train_median": float,
                                     "n_imputed": {"train": int, "val": int, "test": int}}}
                          every numeric column is listed; the counts are 0 where nothing was NaN
    "openml":             {"data_id", "name", "version", "licence", "file_id", "md5_checksum"}
                          ``data_id``, ``file_id`` and ``md5_checksum`` come from the ``TabSpec``
                          pin (``load_table`` asserted the record agrees); ``name``, ``version``
                          and ``licence`` are what the record said

The one-hot slot rule ``min(n_levels_train, 15) + 1`` (03 R6, 01 §2.2) is NOT applied here: it is
the tokenizer's rule. It derives from ``train_level_counts``: ``n_levels_train`` is the number of
codes whose train count is > 0 (``__missing__`` included when it occurs in train; a declared level
with count 0 does not count); the 15 most frequent train levels (ties by ascending code) keep
their slots, and a last pooled slot takes every rarer or unseen level. Counts, not slots, are the
pinned artifact.

Preprocessing constants: z-score ``(x - mean) / (std + 1e-8)`` with train mean and ddof-0 std,
computed in float64 after the median fill (so imputed train cells take part in the statistics).
A numeric column that is constant in train becomes exactly 0 in every split (``constant: true``
in ``norm_stats.json``, with the number of val/test cells that differed from the constant).
"""

import gzip
import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import fetch_openml

from jepa_mu.data.io import write_npz
from jepa_mu.data.registry import (
    MANIFEST_EXTRA,
    MEDPROBE_K,
    MU_SUBSAMPLE_K,
    OBSERVED_COUNTS,
    DatasetEntry,
    IntegrityError,
    register,
)
from jepa_mu.data.splits import subset, tabular_split, write_index_file
from jepa_mu.data.ts_common import label_map
from jepa_mu.utils.hashing import canonical_json

EPSILON = 1e-8  # 03 §3.1 convention, same placement as Tasks 7 and 8
SEED = 0
TEST_FRAC, VAL_FRAC = 0.2, 0.1  # R7: n_test = rhu(0.2 n), n_val = rhu(0.1 (n - n_test))
MISSING = "__missing__"
TARGET = "class"  # every pool row's default target attribute (03 §2.3)
SCHEMA_VERSION = 1
_CALL = {False: "as_frame=True, parser='pandas'", True: "as_frame=False, parser='liac-arff'"}
_LICENSE = (
    "Public dataset redistributed by OpenML (the record's licence field is copied into "
    "manifest['tabular']['openml']['licence'])."
)


@dataclass(frozen=True)
class TabSpec:
    """One OpenML pool row: what the record must look like, and the pinned split sizes.

    ``sparse`` selects the ALOI call (``as_frame=False``, ``parser="liac-arff"``, densified to
    float32, integral labels, exactly ``classes`` of them); every other row uses the pandas frame.
    """

    slug: str
    data_id: int
    name: str
    version: int
    file_id: str  # OpenML file id of the data file (pinned; asserted at fetch)
    md5_checksum: str  # md5 of the decompressed data file, as the description states
    rows: int
    numeric: int
    categorical: int
    classes: int
    splits: tuple[int, int, int]  # pinned train / val / test counts (03 §1b.3)
    sparse: bool = False

    @property
    def features(self) -> int:
        return self.numeric + self.categorical

    def published_counts(self) -> dict:
        """The pre-registered table the registry compares to ``observed_counts.json``."""
        return {
            "rows": self.rows,
            "features": self.features,
            "numeric": self.numeric,
            "categorical": self.categorical,
            "classes": self.classes,
        }

    def config(self) -> dict:
        """What joins the function and module source in ``prep_version`` (03 §7 rule ii)."""
        return {
            "data_id": self.data_id,
            "name": self.name,
            "version": self.version,
            "file_id": self.file_id,
            "md5_checksum": self.md5_checksum,
            "published_counts": self.published_counts(),
            "splits": list(self.splits),
            "loader": "aloi: as_frame=False, parser=liac-arff"
            if self.sparse
            else "as_frame=True, parser=pandas",
            "test_frac": str(TEST_FRAC),
            "val_frac": str(VAL_FRAC),
            "seed": SEED,
            "zscore": {"ddof": 0, "epsilon": EPSILON, "epsilon_placement": "std+epsilon"},
            "impute": {"numeric": "train median", "categorical": MISSING},
            "cat_code_order": "declared nominal_value order, __missing__ appended last",
            "raw_digest": "decompressed ARFF + data-defining metadata projection "
            "(incl. format, is_row_identifier)",
            "label_order": "numeric if every label parses as a number, else lexicographic",
            "medprobe_k": MEDPROBE_K,
            "mu_subsample_k": MU_SUBSAMPLE_K,
        }


# slug -> (spec, role, slot). Counts: 03 §1b.3 and the §2.3 verification table.
POOL: dict[str, tuple[TabSpec, str, str]] = {
    "adult": (
        TabSpec(
            "adult", 1590, "adult", 2, "1595261", "bb6510925e5d4b23d136715febb2cdf5",
            48842, 6, 8, 2, (35167, 3907, 9768),
        ),
        "primary", "TAB-1",
    ),
    "helena": (
        TabSpec(
            "helena", 41169, "helena", 1, "19335692", "59aa07f11a37efd3c183b505c3ced558",
            65196, 27, 0, 100, (46941, 5216, 13039),
        ),
        "primary", "TAB-2",
    ),
    "jannis": (
        TabSpec(
            "jannis", 41168, "jannis", 1, "19335691", "d746ee8959c97962216063096aa3be5f",
            83733, 54, 0, 4, (60287, 6699, 16747),
        ),
        "primary", "TAB-3",
    ),
    "higgs": (
        TabSpec(
            "higgs", 23512, "higgs", 2, "2063675", "1a216f3bb3f6a961b4023179fca78452",
            98050, 28, 0, 2, (70596, 7844, 19610),
        ),
        "alternate", "TAB-alt",
    ),
    "aloi": (
        TabSpec(
            "aloi", 1592, "aloi", 1, "1595682", "8f8c7c20a27a2a27fa78bfd4221fdba6",
            108000, 128, 0, 1000, (77760, 8640, 21600), sparse=True,
        ),
        "alternate", "TAB-alt",
    ),
}  # fmt: skip


# ------------------------------------------------------------------ OpenML boundary


@dataclass
class Table:
    """One OpenML record in memory. ``cat_codes`` are the ARFF-declared category indices, -1 = NaN."""

    details: dict
    num_names: list[str]
    num: np.ndarray  # (n, Fn) float64, NaN kept
    cat_names: list[str]
    cat_levels: dict[str, list[str]]  # declared level strings, in declared order
    cat_codes: np.ndarray  # (n, Fc) int64
    labels: np.ndarray  # (n,) str


def _sparse_target(spec: TabSpec, data_home: Path, details: dict, n_rows: int) -> np.ndarray:
    """The true target column of a sparse ARFF, read from the cached file (float64, length n).

    Why this exists (found at the first real ALOI fetch, 2026-11-09; 03 §2.3, ALOI target repair): sklearn 1.9.1's
    ``_sparse_data_to_array`` allocates ``y = np.empty(...)`` and then assigns only the sparse
    file's *stored* entries. A sparse ARFF omits zeros, and ALOI's target is the numeric class
    value, so every row of the class whose value is 0 (108 rows) is left as uninitialised memory:
    ``fetch_openml(1592, as_frame=False, parser="liac-arff")`` returns denormal garbage there
    (1e-310, 5e-324, ...), which the pinned label rule rightly rejects, and which changes from run
    to run. The cached file is parsed again with the same vendored liac-arff parser (the one sklearn
    itself calls) and unstored target cells are 0, as the format defines. Nothing else about the
    pinned call changes (X is still sklearn's), and sklearn's own y must agree with this one on
    every stored cell.
    """
    from sklearn.externals import _arff

    files = sorted(Path(data_home).rglob(f"download/{details['file_id']}/*.gz"))
    if len(files) != 1:
        raise IntegrityError(
            f"[{spec.slug}] expected one cached ARFF for file {details['file_id']}"
        )
    with gzip.open(files[0], "rt", encoding="utf-8") as f:
        doc = _arff.load(f, encode_nominal=False, return_type=_arff.COO)
    names = [a[0] for a in doc["attributes"]]
    target = details["default_target_attribute"]  # load_table pinned it to TARGET
    if target not in names:
        raise IntegrityError(f"[{spec.slug}] target attribute {target!r} not in the ARFF header")
    values, rows, cols = (np.asarray(v) for v in doc["data"])
    keep = cols == names.index(target)
    y = np.zeros(n_rows, dtype=np.float64)
    y[rows[keep]] = values[keep]
    return y


def _aloi_labels(y, spec: TabSpec) -> np.ndarray:
    """03 §2.3 ALOI label rule (Flag 18): integral floats -> int64, exactly ``classes`` of them."""
    y_f = np.asarray(y).astype(np.float64)
    if not np.isfinite(y_f).all() or not (y_f == np.floor(y_f)).all():
        raise IntegrityError(
            f"[{spec.slug}] label rule: every target value must be a finite integer (Flag 18)"
        )
    y_i = y_f.astype(np.int64)
    n_classes = int(np.unique(y_i).size)
    if n_classes != spec.classes:
        raise IntegrityError(
            f"[{spec.slug}] check 2 (published counts): classes = {n_classes} in the targets, "
            f"pre-registered {spec.classes} (Flag 18)"
        )
    return y_i.astype(str)


def load_table(spec: TabSpec, data_home: Path) -> Table:
    """Open the record through sklearn (cache = ``data_home``), verify it, split it by type.

    Verification happens here, before any processed file exists: name, version, rows, numeric
    and categorical feature counts, class count (03 §2.3: "if any id resolves to different
    shapes, stop and resolve manually, never auto-accept").
    """
    kw = {"data_id": spec.data_id, "data_home": str(data_home)}
    if spec.sparse:  # 03 §2.3: fetch_openml raises with as_frame=True on a sparse ARFF
        bunch = fetch_openml(as_frame=False, parser="liac-arff", **kw)
    else:
        bunch = fetch_openml(as_frame=True, parser="pandas", **kw)
    details = dict(bunch.details)
    for field, got, want in (
        ("name", details.get("name"), spec.name),
        ("version", int(details.get("version", -1)), spec.version),
        ("file_id", str(details.get("file_id")), spec.file_id),
        ("md5_checksum", details.get("md5_checksum"), spec.md5_checksum),
        ("default_target_attribute", details.get("default_target_attribute"), TARGET),
    ):
        if got != want:
            raise IntegrityError(
                f"[{spec.slug}] check 2: {field} = {got!r} for OpenML id {spec.data_id}, "
                f"pre-registered {want!r} (03 §1b.2, §2.3). A mismatch aborts; it is never re-pinned."
            )
    if spec.sparse:
        X = bunch.data
        dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        num = dense.astype(np.float32).astype(np.float64)  # 03 §2.3: densified to float32
        y = _sparse_target(spec, data_home, details, num.shape[0])
        stored = y != 0  # sklearn's y is only defined on the stored cells (see _sparse_target)
        if not np.array_equal(np.asarray(bunch.target, dtype=np.float64)[stored], y[stored]):
            raise IntegrityError(f"[{spec.slug}] sklearn's target disagrees with the ARFF file")
        table = Table(
            details, [str(c) for c in bunch.feature_names], num, [], {},
            np.empty((num.shape[0], 0), dtype=np.int64), _aloi_labels(y, spec),
        )  # fmt: skip
    else:
        table = _table_from_frame(spec, details, bunch.data, bunch.target, data_home)
    _check_counts(spec, table)
    return table


def _cached_json(spec: TabSpec, data_home: Path, kind: str = "") -> dict:
    """One of sklearn's cached OpenML API records: ``api/v1/json/data/[<kind>/]<id>.gz``."""
    base = Path(data_home, "openml", "openml.org", "api", "v1", "json", "data", kind)
    path = base / f"{spec.data_id}.gz"
    if not path.is_file():
        raise IntegrityError(f"[{spec.slug}] cached OpenML record {path} is missing")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _features(spec: TabSpec, data_home: Path) -> list[dict]:
    feats = _cached_json(spec, data_home, "features")["data_features"]["feature"]
    return sorted(feats, key=lambda f: int(f["index"]))


def declared_levels(spec: TabSpec, data_home: Path) -> dict[str, list[str]]:
    """Per nominal feature, the categories in the order the OpenML record declares them (R6)."""
    out = {}
    for f in _features(spec, data_home):
        if f["data_type"] == "nominal" and f["name"] != TARGET:
            levels = [str(v) for v in f["nominal_value"]]
            if len(set(levels)) != len(levels):
                raise IntegrityError(
                    f"[{spec.slug}] column {f['name']!r} declares duplicate levels"
                )
            out[f["name"]] = levels
    return out


def _table_from_frame(
    spec: TabSpec, details: dict, X: pd.DataFrame, y: pd.Series, data_home: Path
) -> Table:
    num_names, cat_names = [], []
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            cat_names.append(str(c))
        elif X[c].dtype.kind in "iuf":
            num_names.append(str(c))
        else:
            raise IntegrityError(f"[{spec.slug}] column {c!r} has unsupported dtype {X[c].dtype}")
    num = np.column_stack(
        [X[c].to_numpy(dtype=np.float64) for c in X.columns if str(c) in num_names]
    ) if num_names else np.empty((len(X), 0))  # fmt: skip
    # pandas returns the SORTED, OBSERVED levels; 03 R6 pins the DECLARED order (a property of the
    # pinned file, not of which rows are present), so every column is recoded to ``nominal_value``.
    declared = declared_levels(spec, data_home)
    if sorted(declared) != sorted(cat_names):
        raise IntegrityError(
            f"[{spec.slug}] nominal columns of the features record {sorted(declared)} != "
            f"categorical columns of the frame {sorted(cat_names)}"
        )
    levels: dict[str, list[str]] = {}
    codes = []
    for c in cat_names:
        col, levels[c] = X[c], declared[c]
        if col.isna().all():  # no level is observed: there is nothing to recode or to learn from
            raise IntegrityError(f"[{spec.slug}] column {c!r}: every value is NaN")
        index = {v: i for i, v in enumerate(levels[c])}
        observed = [str(v) for v in col.cat.categories]
        unknown = sorted(set(observed) - set(index))
        if unknown:
            raise IntegrityError(
                f"[{spec.slug}] column {c!r} holds level(s) {unknown[:5]} that the record does "
                "not declare"
            )
        remap = np.array([index[v] for v in observed], dtype=np.int64)
        raw = col.cat.codes.to_numpy(dtype=np.int64)
        codes.append(np.where(raw >= 0, remap[np.maximum(raw, 0)], -1))
    cat = np.column_stack(codes) if codes else np.empty((len(X), 0), dtype=np.int64)
    if y.isna().any():
        raise IntegrityError(f"[{spec.slug}] the target has missing values")
    return Table(details, num_names, num, cat_names, levels, cat, y.astype(str).to_numpy())


def observed_counts(table: Table) -> dict:
    return {
        "rows": int(table.labels.shape[0]),
        "features": len(table.num_names) + len(table.cat_names),
        "numeric": len(table.num_names),
        "categorical": len(table.cat_names),
        "classes": int(np.unique(table.labels).size),
    }


def _check_counts(spec: TabSpec, table: Table) -> None:
    observed, want = observed_counts(table), spec.published_counts()
    for key in ("rows", "numeric", "categorical", "classes", "features"):
        if observed[key] != want[key]:
            raise IntegrityError(
                f"[{spec.slug}] check 2 (published counts): {key} = {observed[key]} in OpenML "
                f"id {spec.data_id}, pre-registered {want[key]} (03 §1b.3). A mismatch aborts; "
                "it is never re-pinned."
            )


def _data_file(spec: TabSpec, raw_dir: Path) -> Path:
    files = sorted(Path(raw_dir).rglob(f"download/{spec.file_id}/*.gz"))
    if len(files) != 1:
        raise IntegrityError(f"[{spec.slug}] expected one cached data file for file {spec.file_id}")
    return files[0]


_DESCRIPTION_KEYS = (
    "name", "version", "format", "file_id", "md5_checksum", "default_target_attribute",
    "ignore_attribute", "row_id_attribute",
)  # fmt: skip
_FEATURE_KEYS = (
    "index", "name", "data_type", "is_target", "is_ignore", "is_row_identifier", "nominal_value",
)  # fmt: skip


def raw_digest_tab(spec: TabSpec, raw_dir: Path) -> dict[str, str]:
    """Check-1 digest of an OpenML raw dir: the decompressed ARFF plus the data-defining metadata.

    Everything else in the cache (description text, tags, status, qualities, the compressor's
    bytes) may change upstream without changing the dataset, so it is stored but not hashed.
    """
    h = hashlib.sha256()
    with gzip.open(_data_file(spec, raw_dir), "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    desc = _cached_json(spec, raw_dir)["data_set_description"]
    projection = {
        "description": {k: desc.get(k) for k in _DESCRIPTION_KEYS},
        "features": [{k: f.get(k) for k in _FEATURE_KEYS} for f in _features(spec, raw_dir)],
    }
    return {
        "arff_decompressed_sha256": h.hexdigest(),
        "metadata_projection_sha256": hashlib.sha256(
            canonical_json(projection).encode("utf-8")
        ).hexdigest(),
    }


def fetch_tab(spec: TabSpec, raw_dir: Path) -> None:
    """Fill ``raw_dir`` with sklearn's cache of the record, verified.

    ``data_home`` is ``raw_dir`` itself, so sklearn writes nowhere else. The checks of
    ``load_table`` run here: a mismatching record raises and the registry discards the partial
    directory, so nothing is ever installed or hashed for it.
    """
    load_table(spec, Path(raw_dir))


# ------------------------------------------------------------------ prep


def train_label_map(y_train, y_val, y_test) -> dict[str, int]:
    """Label string -> dense index from the TRAIN labels; val/test must be a subset of them."""
    train = {str(v) for v in y_train}
    for name, y in (("val", y_val), ("test", y_test)):
        unseen = sorted({str(v) for v in y} - train)
        if unseen:
            raise IntegrityError(
                f"label(s) {unseen[:5]} in the {name} split are not in train (a class absent "
                "from train cannot be indexed; the stratified split should prevent this)"
            )
    return label_map(y_train)


def _numeric_block(num: np.ndarray, names: list[str], splits: dict[str, np.ndarray]):
    """Median fill + z-score with train statistics. Returns (x float32, norm stats, imputation)."""
    tr = splits["train"]
    x = np.zeros(num.shape, dtype=np.float32)
    columns, imputation = {}, {}
    for j, name in enumerate(names):
        col = num[:, j].copy()
        if np.isinf(col).any():
            raise IntegrityError(f"column {name!r} has Inf (03 §3.1 guard)")
        nan = np.isnan(col)
        if nan[tr].all():
            raise IntegrityError(f"column {name!r} is entirely NaN in train; no median exists")
        median = float(np.median(col[tr][~nan[tr]]))
        col[nan] = median
        mean, std = float(col[tr].mean()), float(col[tr].std())  # ddof 0, after the fill
        constant = bool(np.ptp(col[tr]) == 0)
        stat = {"mean": mean, "std": std, "median": median, "constant": constant}
        if constant:
            # a constant train column carries no signal; exactly 0 in every split, like Tasks 7/8
            x[:, j] = 0.0
            held = np.concatenate([splits["val"], splits["test"]])
            stat["n_heldout_off_constant"] = int((col[held] != col[tr][0]).sum())
        else:
            x[:, j] = ((col - mean) / (std + EPSILON)).astype(np.float32)
        columns[name] = stat
        imputation[name] = {
            "train_median": median,
            "n_imputed": {s: int(nan[i].sum()) for s, i in splits.items()},
        }
    return x, columns, imputation


def _cat_block(table: Table, tr: np.ndarray):
    """Codes with NaN -> ``__missing__`` (appended last, only where a NaN occurs) + train counts."""
    codes = table.cat_codes.copy()
    levels, counts, n_missing = {}, {}, {}
    for j, name in enumerate(table.cat_names):
        lv = list(table.cat_levels[name])
        if MISSING in lv:
            raise IntegrityError(f"column {name!r} already declares a level {MISSING!r}")
        nan = codes[:, j] < 0
        n_missing[name] = int(nan.sum())
        if nan.any():
            lv.append(MISSING)
            codes[nan, j] = len(lv) - 1
        levels[name] = lv
        counts[name] = np.bincount(codes[tr, j], minlength=len(lv)).tolist()
    return codes, levels, counts, n_missing


def prepare_tab(raw_dir: Path, out_dir: Path, spec: TabSpec) -> None:
    """Build every file of the registry's ``prep`` contract for one OpenML dataset."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    table = load_table(spec, raw_dir)  # verified before anything below
    observed = observed_counts(table)

    # The split sees the dense int64 labels (numeric order), never the strings (Flag 18).
    provisional = label_map(table.labels)
    y_all = np.array([provisional[v] for v in table.labels], dtype=np.int64)
    tr, va, te = tabular_split(y_all, TEST_FRAC, VAL_FRAC, SEED)
    sizes = (int(tr.size), int(va.size), int(te.size))
    if sizes != spec.splits:
        raise IntegrityError(
            f"[{spec.slug}] split counts {sizes} (train/val/test) != pinned {spec.splits} "
            "(03 §1b.3, R7). A mismatch aborts; it is never re-pinned."
        )
    lmap = train_label_map(table.labels[tr], table.labels[va], table.labels[te])
    if lmap != provisional:  # same set of classes in train as in the data, hence the same map
        raise IntegrityError(f"[{spec.slug}] some class is absent from the train split")

    splits = {"train": tr, "val": va, "test": te}
    x, columns, imputation = _numeric_block(table.num, table.num_names, splits)
    cat, levels, counts, n_missing = _cat_block(table, tr)
    if not np.isfinite(x).all():
        raise IntegrityError(f"[{spec.slug}] non-finite values after preprocessing")

    (out_dir / "splits").mkdir(parents=True, exist_ok=True)
    for name, idx in splits.items():
        write_npz(out_dir / f"{name}.npz", x=x[idx], cat=cat[idx], y=y_all[idx])
        write_index_file(out_dir / "splits" / f"{name}.json", idx, seed=SEED)
    write_index_file(out_dir / "medprobe.json", subset(tr.size, MEDPROBE_K, SEED), seed=SEED)
    write_index_file(
        out_dir / "mu_subsample.json", subset(tr.size, MU_SUBSAMPLE_K, SEED), seed=SEED
    )

    stats = {
        "kind": "per-column z-score with train-split statistics (after the train-median fill)",
        "ddof": 0,
        "epsilon": EPSILON,
        "epsilon_placement": "(x - mean) / (std + epsilon); a train-constant column -> 0",
        "columns": columns,
    }
    (out_dir / "norm_stats.json").write_text(canonical_json(stats), encoding="utf-8")
    (out_dir / OBSERVED_COUNTS).write_text(canonical_json(observed), encoding="utf-8")
    extra = {
        "label_map": lmap,
        "tabular": {
            "schema_version": SCHEMA_VERSION,
            "numeric_columns": table.num_names,
            "categorical_columns": table.cat_names,
            "levels": levels,
            "train_level_counts": counts,
            "n_missing": n_missing,
            "imputation": imputation,
            "openml": {
                "data_id": spec.data_id,
                "name": table.details.get("name"),
                "version": int(table.details["version"]),
                "licence": table.details.get("licence"),
                "file_id": spec.file_id,
                "md5_checksum": spec.md5_checksum,
            },
        },
    }
    (out_dir / MANIFEST_EXTRA).write_text(canonical_json(extra), encoding="utf-8")


def prep_adult(raw_dir: Path, out_dir: Path) -> None:
    prepare_tab(raw_dir, out_dir, POOL["adult"][0])


def prep_helena(raw_dir: Path, out_dir: Path) -> None:
    prepare_tab(raw_dir, out_dir, POOL["helena"][0])


def prep_jannis(raw_dir: Path, out_dir: Path) -> None:
    prepare_tab(raw_dir, out_dir, POOL["jannis"][0])


def prep_higgs(raw_dir: Path, out_dir: Path) -> None:
    prepare_tab(raw_dir, out_dir, POOL["higgs"][0])


def prep_aloi(raw_dir: Path, out_dir: Path) -> None:
    prepare_tab(raw_dir, out_dir, POOL["aloi"][0])


_PREPS = {slug: globals()[f"prep_{slug}"] for slug in POOL}

ENTRIES = tuple(
    register(
        DatasetEntry(
            slug=slug,
            domain="tab",
            role=role,
            fetch=partial(fetch_tab, spec),
            raw_digest=partial(raw_digest_tab, spec),
            prep=_PREPS[slug],
            published_counts=spec.published_counts(),
            prep_config=spec.config(),
            meta={
                "name": spec.name,
                "slot": slot,
                "source_url": f"https://www.openml.org/d/{spec.data_id}",
                "loader": f"scikit-learn=={sklearn.__version__} fetch_openml({_CALL[spec.sparse]})",
                "license_note": _LICENSE,
            },
        )
    )
    for slug, (spec, role, slot) in POOL.items()
)  # fmt: skip
