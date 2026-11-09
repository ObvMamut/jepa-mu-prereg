"""CIFAR-100 anchor (03 §1b row 9, §2.4, §3.4): the dataset behind `cifar100` and its smoke cells.

Only ``cifar100`` is a dataset. The 17 smoke slugs of 03 §1b.5 (``cifar100ctx*``, ``cifar100pis*``)
are mu *cells* over these same arrays, differing in the mask scale or the predictor init gain, so
they have no registry entry of their own (Task 13 maps those slugs to this dataset).

Source (03 §2.4 names torchvision as the loader and ``urllib`` + ``tarfile`` + ``pickle`` as its
fallback; Phase-1 imports neither torch nor torchvision here, so the fallback is the loader)::

    https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz   (161 MB, about 54 KB/s from here)

downloaded with ``download.fetch_url`` (resumable over HTTP Range, sha256-checked) into
``<data_root>/downloads/``, then extracted with ``tarfile`` (``filter="data"``) into the raw dir
as ``cifar-100-python/{train,test,meta,file.txt~}``. ``CIFAR_SHA256`` was computed on the first
real download and cross-checked against the md5 torchvision publishes for the same file
(``eb9058c3a382ffc7106e4002c42a8d85``). The pickles are read with the stdlib ``pickle`` only after
that sha256 matched, which is what makes unpickling them safe.

Processed (03 §3.4, §4)::

    full dataset order = the 50,000 official train images, then the 10,000 official test images
    test  = the official test set, kept as published
    val   = rhu(0.1 * 50,000) = 5,000 images, stratified out of the official train, seed 0
    train = the other 45,000
    x     (n, 3, 32, 32) float32   (pixel / 255 - mean_c) / (std_c + 1e-8), per channel c
    y     (n,) int64               the FINE label, already dense 0..99 (``label_map`` is identity)

The channel statistics are the mean and population std (ddof 0) over the 45,000 *train-split*
images and all their pixels, so val and test never enter them. They are computed from exact
integer sums of the uint8 pixels, then divided, so they carry no accumulation error. Pixels are
scaled to [0, 1] first (the torchvision ``ToTensor`` convention); the 1e-8 sits next to the std
exactly as in Tasks 7 and 8. No augmentation anywhere (03 §3.4).
"""

import pickle
import posixpath
import tarfile
import urllib.parse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np

from jepa_mu.data.download import downloads_dir, fetch_url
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
from jepa_mu.data.splits import holdout, subset, write_index_file
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.numeric import round_half_up

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR_SHA256 = "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"
CIFAR_TORCHVISION_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"  # documentation of the cross-check
EPSILON = 1e-8
VAL_FRAC = 0.1
SEED = 0
_ROOT = "cifar-100-python"
_FILES = ("file.txt~", "meta", "test", "train")
_CHUNK = 5000  # images per pass: keeps the float64 temporaries small


@dataclass(frozen=True)
class CifarSpec:
    slug: str
    train: int
    test: int
    classes: int
    channels: int = 3
    height: int = 32
    width: int = 32

    @property
    def val(self) -> int:
        return round_half_up(Fraction(str(VAL_FRAC)) * self.train)  # 5,000 for 50,000

    @property
    def splits(self) -> tuple[int, int, int]:
        return (self.train - self.val, self.val, self.test)

    def published_counts(self) -> dict:
        return {
            "train": self.train,
            "test": self.test,
            "classes": self.classes,
            "channels": self.channels,
            "height": self.height,
            "width": self.width,
        }

    def config(self) -> dict:
        return {
            "published_counts": self.published_counts(),
            "url": CIFAR_URL,
            "sha256": CIFAR_SHA256,
            "labels": "fine",
            "scale": 255,
            "zscore": {"ddof": 0, "epsilon": EPSILON, "epsilon_placement": "std+epsilon"},
            "val_frac": str(VAL_FRAC),
            "seed": SEED,
            "medprobe_k": MEDPROBE_K,
            "mu_subsample_k": MU_SUBSAMPLE_K,
        }


SPEC = CifarSpec("cifar100", train=50_000, test=10_000, classes=100)


# ------------------------------------------------------------------ fetch


def _member_name(name: str) -> str:
    return posixpath.normpath(name)


def safe_extract(tar_path: Path, dest: Path) -> None:
    """Extract exactly ``cifar-100-python/{file.txt~, meta, test, train}`` and nothing else.

    Every member name is checked before the first byte is written, so a hostile or damaged
    archive installs nothing: absolute or ``..`` names are "unsafe", anything outside the four
    expected files (and their directory) is "unexpected". ``filter="data"`` is the stdlib's
    second line of defence.
    """
    expected = {f"{_ROOT}/{f}" for f in _FILES}
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            files = []
            for m in members:
                name = _member_name(m.name)
                if name.startswith("/") or ".." in name.split("/"):
                    raise IntegrityError(f"{tar_path.name}: unsafe member name {m.name!r}")
                if name == _ROOT and m.isdir():
                    continue
                if name not in expected or not m.isfile():
                    raise IntegrityError(f"{tar_path.name}: unexpected member {m.name!r}")
                files.append(m)
            missing = expected - {_member_name(m.name) for m in files}
            if missing:
                raise IntegrityError(f"{tar_path.name}: missing members {sorted(missing)}")
            for m in files:
                tf.extract(m, dest, filter="data")
    except tarfile.TarError as e:
        raise IntegrityError(f"{tar_path.name}: unreadable tar archive: {e}") from e


def fetch_cifar(raw_dir: Path, url: str = CIFAR_URL, sha256: str = CIFAR_SHA256) -> None:
    """Download (resumable, sha256-pinned, cached outside the raw dir) and extract into ``raw_dir``."""
    raw_dir = Path(raw_dir)
    name = PurePosixPath(urllib.parse.urlparse(url).path).name
    tarball = fetch_url(url, downloads_dir(raw_dir) / name, sha256=sha256)
    safe_extract(tarball, raw_dir)


# ------------------------------------------------------------------ prep


def _load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")  # safe only because the tarball is sha256-pinned


def _images_and_labels(raw_dir: Path, split: str, spec: CifarSpec):
    doc = _load(Path(raw_dir) / _ROOT / split)
    try:
        data, labels = doc[b"data"], np.asarray(doc[b"fine_labels"], dtype=np.int64)
    except KeyError as e:
        raise IntegrityError(f"[{spec.slug}] {split}: pickle lacks {e}") from e
    width = spec.channels * spec.height * spec.width
    if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != width:
        raise IntegrityError(f"[{spec.slug}] {split}: data is {data.dtype}{data.shape}, want uint8 (n, {width})")  # fmt: skip
    if labels.shape[0] != data.shape[0]:
        raise IntegrityError(f"[{spec.slug}] {split}: {labels.shape[0]} labels for {data.shape[0]} images")  # fmt: skip
    return data.reshape(-1, spec.channels, spec.height, spec.width), labels


def channel_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std (ddof 0) of uint8 ``x`` (n, C, H, W) in [0, 1] units.

    Exact integer sums (int64 cannot overflow: 45,000 * 1,024 * 255^2 ~ 3e12), one division."""
    s1 = np.zeros(x.shape[1], dtype=np.int64)
    s2 = np.zeros(x.shape[1], dtype=np.int64)
    for i in range(0, x.shape[0], _CHUNK):
        c = x[i : i + _CHUNK].astype(np.int64)
        s1 += c.sum(axis=(0, 2, 3))
        s2 += (c * c).sum(axis=(0, 2, 3))
    count = x.shape[0] * x.shape[2] * x.shape[3]
    mean255 = s1 / count
    var255 = np.maximum(s2 / count - mean255**2, 0.0)
    return mean255 / 255.0, np.sqrt(var255) / 255.0


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """``(x / 255 - mean) / (std + 1e-8)`` per channel, float64 arithmetic, float32 result."""
    out = np.empty(x.shape, dtype=np.float32)
    m, s = mean[None, :, None, None], std[None, :, None, None]
    for i in range(0, x.shape[0], _CHUNK):
        out[i : i + _CHUNK] = ((x[i : i + _CHUNK] / 255.0 - m) / (s + EPSILON)).astype(np.float32)
    return out


def prepare_cifar(raw_dir: Path, out_dir: Path, spec: CifarSpec) -> None:
    """Build every file of the registry's ``prep`` contract for CIFAR-100."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    x_tr, y_tr = _images_and_labels(raw_dir, "train", spec)
    x_te, y_te = _images_and_labels(raw_dir, "test", spec)
    observed = {
        "train": int(x_tr.shape[0]),
        "test": int(x_te.shape[0]),
        "classes": int(np.unique(np.concatenate([y_tr, y_te])).size),
        "channels": int(x_tr.shape[1]),
        "height": int(x_tr.shape[2]),
        "width": int(x_tr.shape[3]),
    }
    for key, want in spec.published_counts().items():
        if observed[key] != want:
            raise IntegrityError(
                f"[{spec.slug}] check 2 (published counts): {key} = {observed[key]} in raw, "
                f"pre-registered {want} (03 §1b.3). A mismatch aborts; it is never re-pinned."
            )
    if not np.array_equal(np.unique(np.concatenate([y_tr, y_te])), np.arange(spec.classes)):
        raise IntegrityError(f"[{spec.slug}] fine labels are not dense in [0, {spec.classes})")
    names = [v.decode("ascii") for v in _load(raw_dir / _ROOT / "meta")[b"fine_label_names"]]
    if len(names) != spec.classes:
        raise IntegrityError(f"[{spec.slug}] meta lists {len(names)} fine labels, want {spec.classes}")  # fmt: skip

    # Index files address the full dataset: official train rows first, then official test.
    train_pos, val_pos = holdout(y_tr, VAL_FRAC, seed=SEED)
    test_pos = np.arange(spec.train, spec.train + spec.test, dtype=np.int64)
    if (train_pos.size, val_pos.size, test_pos.size) != spec.splits:
        raise IntegrityError(
            f"[{spec.slug}] split counts {(train_pos.size, val_pos.size, test_pos.size)} != "
            f"pinned {spec.splits}"
        )
    mean, std = channel_stats(x_tr[train_pos])  # the 45,000 train images only
    if not (std > 0).all():
        raise IntegrityError(f"[{spec.slug}] a channel is constant in train")

    (out_dir / "splits").mkdir(parents=True, exist_ok=True)
    sources = {
        "train": (x_tr, y_tr, train_pos),
        "val": (x_tr, y_tr, val_pos),
        "test": (x_te, y_te, np.arange(spec.test)),
    }
    for name, (x_src, y_src, rows) in sources.items():
        write_npz(out_dir / f"{name}.npz", x=normalize(x_src[rows], mean, std), y=y_src[rows])
    for name, idx in (("train", train_pos), ("val", val_pos), ("test", test_pos)):
        write_index_file(out_dir / "splits" / f"{name}.json", idx, seed=SEED)
    write_index_file(out_dir / "medprobe.json", subset(train_pos.size, MEDPROBE_K, SEED), seed=SEED)
    write_index_file(out_dir / "mu_subsample.json", subset(train_pos.size, MU_SUBSAMPLE_K, SEED), seed=SEED)  # fmt: skip

    stats = {
        "kind": "per-channel z-score with train-split statistics",
        "ddof": 0,
        "epsilon": EPSILON,
        "epsilon_placement": "(x / scale - mean) / (std + epsilon)",
        "scale": 255,
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "n_train_images": int(train_pos.size),
    }
    (out_dir / "norm_stats.json").write_text(canonical_json(stats), encoding="utf-8")
    (out_dir / OBSERVED_COUNTS).write_text(canonical_json(observed), encoding="utf-8")
    extra = {
        "label_map": {str(i): i for i in range(spec.classes)},
        "label_names": names,
        "labels": "fine",
    }
    (out_dir / MANIFEST_EXTRA).write_text(canonical_json(extra), encoding="utf-8")


def prep_cifar100(raw_dir: Path, out_dir: Path) -> None:
    prepare_cifar(raw_dir, out_dir, SPEC)


ENTRY = register(
    DatasetEntry(
        slug="cifar100",
        domain="anchor",
        role="anchor",
        fetch=fetch_cifar,
        prep=prep_cifar100,
        published_counts=SPEC.published_counts(),
        prep_config=SPEC.config(),
        meta={
            "name": "CIFAR-100",
            "slot": "Anchor",
            "source_url": CIFAR_URL,
            "loader": "urllib (download.fetch_url, pinned sha256) + tarfile(filter='data') + pickle",
            "license_note": (
                "Free for research; no license text ships with the archive. Citation requested: "
                "Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009."
            ),
        },
    )
)
ENTRIES = (ENTRY,)
