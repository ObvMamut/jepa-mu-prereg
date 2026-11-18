"""Shared time-series preprocessing for the UCR/UEA loaders (03 §2.1, §3.1, rules R4a/R4b, R7).

``ucr.py`` and ``uea.py`` only declare *which* archive datasets are in the pool (name, published
counts, irregularity rule). Everything that decides the processed bytes lives here, once:

    aeon .ts files (raw/)          one dataset per raw dir: ``<raw>/<Name>/<Name>_{TRAIN,TEST}.ts``
      -> measure + assert counts   03 §8.2 check 2: train, test, length, channels, classes
      -> NaN / Inf guard           R4a ("interp") is the only way a NaN may survive this step
      -> R4a fill (Melbourne)      linear ``numpy.interp``; leading/trailing = nearest valid;
                                   BEFORE normalization; an all-NaN series becomes all zeros.
                                   Melbourne's two ragged test series are first NaN-padded to L
      -> z-normalize               per series, per channel, own samples, ddof = 0, eps = 1e-8
      -> R4b pad/crop (Arabic)     L = max train length; zero-pad AFTER normalization; crop
      -> val carve                 round_half_up(0.1 * published train), stratified, seed 0
      -> npz + index files         ``x`` float32 (n, c, L), ``y`` int64 dense in [0, C)

Why the order matters: the frozen mu predictions are computed from these arrays (train split
only, 03 §0), so a different fill/normalize/pad order is a different dataset.

Normalization has no train statistics (it is per series), so ``norm_stats.json`` records the
convention instead of numbers; the file exists because the registry requires one.

This module is in ``registry.HELPER_MODULES``: editing it re-versions *every* dataset's
``prep_version`` (03 §7 rule ii), which is the point.
"""

import hashlib
import http.client
import json
import shutil
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from jepa_mu.data.download import DownloadError, downloads_dir, fetch_url
from jepa_mu.data.io import write_npz
from jepa_mu.data.registry import (
    MANIFEST_EXTRA,
    MEDPROBE_K,
    MU_SUBSAMPLE_K,
    OBSERVED_COUNTS,
    IntegrityError,
)
from jepa_mu.data.splits import holdout, subset, write_index_file
from jepa_mu.utils.hashing import canonical_json

EPSILON = 1e-8  # 03 §3.1
VAL_FRAC = 0.1  # 03 R7: n_val = round_half_up(0.1 * published train), done inside ``holdout``
SEED = 0
COUNT_KEYS = ("train", "test", "length", "channels", "classes")


@dataclass(frozen=True)
class TsSpec:
    """One time-series pool row: the archive name, the pre-registered counts and its rules.

    ``nan_rule``: ``"guard"`` rejects any NaN/Inf (03 §3.1); ``"interp"`` is R4a.
    ``length_rule``: ``"equal"`` requires equal-length series; ``"max_train"`` is R4b and makes
    ``published_counts["length"]`` an *assertion* about the computed train maximum;
    ``"nan_pad"`` (needs ``nan_rule="interp"``) is for a dataset whose series are all L long
    except a few that simply stop early (MelbournePedestrian: two test series of 9 and 21
    samples; 03 R4a does not mention them). The missing tail is missing data: it is padded
    with NaN up to L (the train maximum, asserted equal to the published length) and R4a then
    fills it. A series *longer* than L aborts.
    """

    slug: str
    aeon_name: str
    published_counts: dict
    nan_rule: Literal["guard", "interp"] = "guard"
    length_rule: Literal["equal", "max_train", "nan_pad"] = "equal"

    def __post_init__(self):
        if self.length_rule == "nan_pad" and self.nan_rule != "interp":
            raise ValueError("length_rule='nan_pad' needs nan_rule='interp' to fill the padding")

    def config(self) -> dict:
        """What joins the function and module source in ``prep_version`` (03 §7 rule ii)."""
        return {
            "aeon_name": self.aeon_name,
            "published_counts": self.published_counts,
            "nan_rule": self.nan_rule,
            "length_rule": self.length_rule,
            "znorm": {"ddof": 0, "epsilon": EPSILON, "epsilon_placement": "std+epsilon"},
            "val_frac": str(VAL_FRAC),
            "seed": SEED,
            "medprobe_k": MEDPROBE_K,
            "mu_subsample_k": MU_SUBSAMPLE_K,
        }


# ------------------------------------------------------------------ pure numeric rules


def znorm(x: np.ndarray) -> np.ndarray:
    """Z-normalize along the last axis: ``(x - mean) / (std + EPSILON)``, ddof = 0 (03 §3.1).

    03 §3.1 states "mean 0, std 1 over the series' own samples; eps = 1e-8" without saying
    where eps goes. We pin the additive reading (the one that makes the output std
    ``sigma / (sigma + eps)``, i.e. 1 to within 1e-8 / sigma). A constant series normalizes to
    exactly 0 (R4a: "a constant series normalizes to 0"); without the explicit mask the
    rounding residue of ``x - mean`` would survive as ~1e-8-sized noise.
    """
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(axis=-1, keepdims=True)
    z = centered / (x.std(axis=-1, keepdims=True) + EPSILON)
    return np.where(np.ptp(x, axis=-1, keepdims=True) == 0, 0.0, z)


def fill_nan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R4a: fill NaN per series and channel (last axis) with ``numpy.interp`` on the index axis.

    Interior gaps are linear; leading/trailing gaps take the nearest valid value (what
    ``numpy.interp`` does outside the valid range). A row that is entirely NaN becomes the
    constant 0 row (so ``znorm`` maps it to 0) and is flagged in the returned boolean mask of
    shape ``x.shape[:-1]``. Rows without NaN are returned untouched.
    """
    x = np.array(x, dtype=np.float64)  # copy: never mutate the caller's raw arrays
    rows = x.reshape(-1, x.shape[-1])
    all_nan = np.zeros(rows.shape[0], dtype=bool)
    idx = np.arange(rows.shape[1])
    for i in np.flatnonzero(np.isnan(rows).any(axis=1)):
        valid = ~np.isnan(rows[i])
        if valid.any():
            rows[i] = np.interp(idx, idx[valid], rows[i][valid])
        else:
            rows[i] = 0.0
            all_nan[i] = True
    return rows.reshape(x.shape), all_nan.reshape(x.shape[:-1])


def label_map(labels) -> dict[str, int]:
    """Label string -> dense index: numeric order if every label is a finite number, else
    lexicographic. aeon returns string labels, so ``"1", "10", "2"`` must map to 0, 2, 1
    (sorting the strings would give 0, 1, 2). Built from train *and* test labels."""
    uniq = sorted({str(label) for label in labels})
    try:
        keyed = [(float(label), label) for label in uniq]
        if not all(np.isfinite(v) for v, _ in keyed):
            raise ValueError("a label parses to nan/inf")
        order = [label for _, label in sorted(keyed)]
    except ValueError:
        order = uniq  # already lexicographic
    return {label: i for i, label in enumerate(order)}


# ------------------------------------------------------------------ fetch (Zenodo) + aeon parse

ZENODO_RECORD_URL = "https://zenodo.org/api/records/{}"
USER_AGENT = "jepa-mu-data-fetch/1.0"  # generic on purpose: no email, no identity
RECORD_TIMEOUT = 30.0
RECORD_RETRIES = 2  # extra attempts for the record JSON, transient errors only
RECORD_BACKOFF = 1.0  # seconds; attempt k (from 0) waits RECORD_BACKOFF * 2**k before the next try


def _is_transient(error: BaseException) -> bool:
    """Worth another try: a timeout, a connection that failed or dropped, a 5xx.

    A 4xx (wrong record, rate limit, forbidden), a TLS certificate failure or any other OS error
    will answer the same way next time, so it fails at once.
    """
    if isinstance(error, urllib.error.HTTPError):  # before URLError: HTTPError subclasses it
        return error.code >= 500
    if isinstance(error, urllib.error.URLError):  # DNS, refused, unreachable, timeout in connect
        return not isinstance(error.reason, ssl.SSLError)
    return isinstance(error, TimeoutError | ConnectionError | http.client.HTTPException)


def _zenodo_files(record_id: int, aeon_name: str) -> list[dict]:
    """The record's ``files[]`` (key, size, checksum, links.self), from the keyless JSON API."""
    request = urllib.request.Request(
        ZENODO_RECORD_URL.format(record_id),
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
    )
    for attempt in range(RECORD_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=RECORD_TIMEOUT) as resp:
                body = resp.read()
                promised = resp.headers.get("Content-Length")
            break
        except (OSError, http.client.HTTPException) as e:
            if not _is_transient(e) or attempt == RECORD_RETRIES:
                tries = f" (after {attempt + 1} attempts)" if attempt else ""
                raise DownloadError(f"[{aeon_name}] Zenodo record {record_id}: {e}{tries}") from e
            time.sleep(RECORD_BACKOFF * 2**attempt)
    if promised is not None and promised.isdigit() and int(promised) != len(body):
        raise IntegrityError(
            f"[{aeon_name}] Zenodo record {record_id}: JSON cut short ({len(body)} of "
            f"{promised} bytes); rerun"
        )
    try:
        files = json.loads(body).get("files")
    except (ValueError, AttributeError) as e:
        raise IntegrityError(f"[{aeon_name}] Zenodo record {record_id}: not valid JSON: {e}") from e
    if not files:
        raise IntegrityError(f"[{aeon_name}] Zenodo record {record_id} lists no files")
    return files


def _file_spec(item: dict, record_id: int, aeon_name: str) -> tuple[str, str, int, str, str]:
    """Validate one ``files[]`` item -> (key, url, size, hash algorithm, hex digest)."""
    where = f"[{aeon_name}] Zenodo record {record_id}"
    key = item.get("key")
    if not isinstance(key, str) or not key or Path(key).name != key or key in (".", ".."):
        raise IntegrityError(f"{where}: unusable file key {key!r} (must be a plain file name)")
    links = item.get("links")
    url = links.get("self") if isinstance(links, dict) else None
    if not isinstance(url, str) or not url:
        raise IntegrityError(f"{where}: {key} has no links.self download URL")
    size = item.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise IntegrityError(f"{where}: {key} has no usable size ({size!r})")
    algo, _, digest = str(item.get("checksum") or "").partition(":")
    try:
        fixed_length = hashlib.new(algo, usedforsecurity=False).digest_size > 0
    except ValueError:
        fixed_length = False
    if not fixed_length:  # unknown, or shake_*: its hexdigest needs a length the record cannot give
        algo = ""
    if not algo or not digest:
        raise IntegrityError(
            f"{where}: {key} has no usable checksum ({item.get('checksum')!r}; "
            "expected '<algorithm>:<hex>')"
        )
    return key, url, size, algo, digest.lower()


def _file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo, usedforsecurity=False)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_aeon(aeon_name: str, raw_dir: Path) -> None:
    """Fetch one archive dataset's Zenodo record into ``<raw_dir>/<aeon_name>/`` and parse it.

    aeon only *parses* (``_load_raw``); the network path is ours. Why: aeon's own downloader
    reads until ``read()`` returns ``b""``, and ``http.client`` returns a short body silently
    when the connection drops, so a truncated ``.ts`` file looks like a finished download (it
    happened: Wafer, Crop and MelbournePedestrian test files were ~0.3-82 % short, and TOFU then
    pinned the bad hashes). It is also not resumable.

    Every file of the record (the same set aeon downloads, including ``_eq``/``_nmv``
    variants) goes through the resumable ``download.fetch_url`` into the persistent cache
    ``<data_root>/downloads/zenodo-<id>/``, is checked against the record's own ``size`` and
    checksum (a mismatch deletes the cached file, so the next call refetches cleanly), and is
    copied to ``raw_dir`` only once *all* files have passed. Last, both published splits are
    parsed, so a file that does not parse can never be hash-pinned either.
    """
    from aeon.datasets.tsc_datasets import tsc_zenodo  # lazy: aeon pulls in numba

    raw_dir = Path(raw_dir)
    try:
        record_id = tsc_zenodo[aeon_name]
    except KeyError:
        raise IntegrityError(
            f"[{aeon_name}] fetch: not a dataset in aeon's pinned Zenodo table (tsc_zenodo)"
        ) from None
    specs = [_file_spec(item, record_id, aeon_name) for item in _zenodo_files(record_id, aeon_name)]

    cache = downloads_dir(raw_dir) / f"zenodo-{record_id}"
    for key, url, size, algo, digest in specs:
        path = fetch_url(url, cache / key)
        actual_size = path.stat().st_size
        actual = _file_digest(path, algo) if actual_size == size else None
        if actual_size != size or actual != digest:
            path.unlink()  # a bad file (or a bad resumed prefix) must not be reused
            detail = (
                f"size {actual_size}, Zenodo says {size} (truncated download)"
                if actual_size != size
                else f"{algo} {actual}, Zenodo says {digest}"
            )
            raise IntegrityError(f"[{aeon_name}] fetch: {key}: {detail}; deleted, rerun")

    target = raw_dir / aeon_name
    target.mkdir(parents=True, exist_ok=True)
    for key, *_ in specs:
        shutil.copyfile(cache / key, target / key)  # copy: the cache is the resume store

    base = [f"{aeon_name}_{s}.ts" for s in ("TRAIN", "TEST")]
    missing = [name for name in base if not (target / name).is_file()]
    if missing:
        raise IntegrityError(f"[{aeon_name}] fetch: aeon did not produce {missing} in {raw_dir}")
    for split in ("train", "test"):
        try:
            _load_raw(raw_dir, aeon_name, split)
        except (OSError, ValueError) as e:  # aeon's parse errors; anything else is a real bug
            raise IntegrityError(
                f"[{aeon_name}] fetch: the {split.upper()} file does not parse: "
                f"{type(e).__name__}: {e}"
            ) from e


def _load_raw(raw_dir: Path, aeon_name: str, split: str):
    """The published split, as shipped: base ``.ts`` files, never the ``_eq``/``_nmv`` ones.

    Both base files must already be in ``<raw_dir>/<aeon_name>/``. aeon downloads whatever it does
    not find, and its downloader is the truncation-prone one ``fetch_aeon`` replaces, so a direct
    call on an incomplete raw dir must fail here and never reach it.
    """
    from aeon.datasets import load_classification

    missing = [
        name
        for name in (f"{aeon_name}_TRAIN.ts", f"{aeon_name}_TEST.ts")
        if not (Path(raw_dir) / aeon_name / name).is_file()
    ]
    if missing:
        raise IntegrityError(
            f"[{aeon_name}] raw: {missing} not found in {Path(raw_dir) / aeon_name}; refusing "
            "to let aeon download them (fetch_aeon is the only network path)"
        )
    return load_classification(
        aeon_name,
        split=split,
        extract_path=str(raw_dir),
        load_equal_length=False,
        load_no_missing=False,
    )


# ------------------------------------------------------------------ prep


def _series_list(X, spec: TsSpec, split: str) -> list[np.ndarray] | np.ndarray:
    if spec.length_rule == "equal":
        if not isinstance(X, np.ndarray):
            raise IntegrityError(
                f"[{spec.slug}] {split}: unequal-length series, but only R4b datasets may be "
                "unequal (03 §3.1)"
            )
        return np.asarray(X, dtype=np.float64)
    return [np.asarray(s, dtype=np.float64) for s in X]


def _guard(series, spec: TsSpec, split: str) -> None:
    for s in series:
        if np.isinf(s).any():
            raise IntegrityError(f"[{spec.slug}] {split}: Inf in the raw data (03 §3.1 guard)")
        if spec.nan_rule == "guard" and np.isnan(s).any():
            raise IntegrityError(
                f"[{spec.slug}] {split}: NaN in the raw data and no rule covers it (03 §3.1 guard)"
            )


def _observed(train, test, y_train, y_test, spec: TsSpec) -> dict:
    shapes = {s.shape[0] for s in (*train, *test)}  # (c, L_i) per series
    if len(shapes) != 1:
        raise IntegrityError(f"[{spec.slug}] channels differ between series: {sorted(shapes)}")
    if spec.length_rule == "equal":
        lengths = {s.shape[1] for s in (*train, *test)}
        if len(lengths) != 1:
            raise IntegrityError(f"[{spec.slug}] length differs between series: {sorted(lengths)}")
        length = lengths.pop()
    else:
        length = max(s.shape[1] for s in train)  # R4b / nan_pad: the TRAIN maximum only
        if spec.length_rule == "nan_pad" and max(s.shape[1] for s in test) > length:
            raise IntegrityError(
                f"[{spec.slug}] length: a test series is longer than the train maximum {length}"
            )
    return {
        "train": len(train),
        "test": len(test),
        "length": int(length),
        "channels": int(shapes.pop()),
        "classes": len(set(map(str, y_train)) | set(map(str, y_test))),
    }


def _assert_counts(observed: dict, spec: TsSpec) -> None:
    for key in COUNT_KEYS:
        if observed[key] != spec.published_counts[key]:
            raise IntegrityError(
                f"[{spec.slug}] check 2 (published counts): {key} = {observed[key]} in raw, "
                f"pre-registered {spec.published_counts[key]} (03 §1b.3). A mismatch aborts; it is "
                "never re-pinned."
            )


def _normalize(series, spec: TsSpec, length: int) -> tuple[np.ndarray, dict]:
    """NaN-pad -> fill (R4a) -> z-normalize -> pad/crop (R4b), per series.

    Returns ``(x, tallies)`` with the counts the manifest records for this dataset.
    """
    tallies = {"all_nan": 0, "cropped": 0, "nan_padded": 0}
    out = np.zeros((len(series), series[0].shape[0], length), dtype=np.float64)
    for i, s in enumerate(series):
        if spec.length_rule == "nan_pad" and s.shape[1] < length:
            s = np.pad(s, ((0, 0), (0, length - s.shape[1])), constant_values=np.nan)
            tallies["nan_padded"] += 1
        if spec.nan_rule == "interp":
            s, all_nan = fill_nan(s)
            tallies["all_nan"] += int(all_nan.sum())
        z = znorm(s)  # over the series' own valid samples, before any padding
        if z.shape[1] > length:
            tallies["cropped"] += 1
        k = min(z.shape[1], length)
        out[i, :, :k] = z[:, :k]  # right-crop; the tail stays 0 = the series' own mean
    return out, tallies


def prepare_ts(raw_dir: Path, out_dir: Path, spec: TsSpec) -> None:
    """Build every file of the registry's ``prep`` contract for one time-series dataset."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    X_tr, y_tr = _load_raw(raw_dir, spec.aeon_name, "train")
    X_te, y_te = _load_raw(raw_dir, spec.aeon_name, "test")
    train = _series_list(X_tr, spec, "train")
    test = _series_list(X_te, spec, "test")
    _guard(train, spec, "train")
    _guard(test, spec, "test")
    observed = _observed(train, test, y_tr, y_te, spec)
    _assert_counts(observed, spec)  # before anything is written

    unseen = sorted({str(v) for v in y_te} - {str(v) for v in y_tr})
    if unseen:  # then the train codes of the union map would depend on test labels
        raise IntegrityError(
            f"[{spec.slug}] label(s) {unseen[:5]} in the test split are not in train; the "
            "train label set must equal the union (a class absent from train cannot be indexed)"
        )
    lmap = label_map([*y_tr, *y_te])
    n_train, length = len(train), observed["length"]
    x_all, tallies = _normalize([*train, *test], spec, length)
    if not np.isfinite(x_all).all():
        raise IntegrityError(f"[{spec.slug}] non-finite values after preprocessing")
    x_all = x_all.astype(np.float32)
    y_all = np.array([lmap[str(label)] for label in [*y_tr, *y_te]], dtype=np.int64)

    # Index files address the full dataset: published train rows first, then published test.
    train_pos, val_pos = holdout(y_all[:n_train], VAL_FRAC, seed=SEED)
    splits = {
        "train": train_pos,
        "val": val_pos,
        "test": np.arange(n_train, n_train + len(test), dtype=np.int64),
    }
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)
    for name, idx in splits.items():
        write_npz(out_dir / f"{name}.npz", x=x_all[idx], y=y_all[idx])
        write_index_file(out_dir / "splits" / f"{name}.json", idx, seed=SEED)
    n_fit = len(train_pos)
    write_index_file(out_dir / "medprobe.json", subset(n_fit, MEDPROBE_K, SEED), seed=SEED)
    write_index_file(out_dir / "mu_subsample.json", subset(n_fit, MU_SUBSAMPLE_K, SEED), seed=SEED)

    stats = {
        "kind": "per-series per-channel z-normalization (no train statistics)",
        "ddof": 0,
        "epsilon": EPSILON,
        "epsilon_placement": "(x - mean) / (std + epsilon); constant series -> 0",
        "nan_rule": spec.nan_rule,
        "length_rule": spec.length_rule,
        "length": length,
    }
    (out_dir / "norm_stats.json").write_text(canonical_json(stats), encoding="utf-8")
    (out_dir / OBSERVED_COUNTS).write_text(canonical_json(observed), encoding="utf-8")
    extra: dict = {"label_map": lmap}
    if spec.nan_rule == "interp":
        extra["n_all_nan_series"] = tallies["all_nan"]  # series x channels; R4a item 4
    if spec.length_rule == "max_train":
        extra["n_cropped_series"] = tallies["cropped"]  # R4b item 2 (only val/test can exceed L)
    if spec.length_rule == "nan_pad":
        extra["n_nan_padded_series"] = tallies["nan_padded"]
    (out_dir / MANIFEST_EXTRA).write_text(canonical_json(extra), encoding="utf-8")
