"""Google Speech Commands v0.02 pool rows: ``sc35`` (SC-A), ``sc35b``, ``sc35c``, ``sc11``.

03 §1b.2 rows 4, 16, 17, 18; §2.2 (source, licence, split), §1b.5 (the 11-class view), R8.

    tarball (pinned URL + sha256) -> raw/speechcommands/<slug>/<word>/*.wav + the two list files
      -> split         the official ``validation_list.txt`` (val) and ``testing_list.txt`` (test);
                       train = every other clip. The list files are hashed with the rest of raw/.
      -> subsample     sc35b / sc35c only: stratified ``train_test_split(train_size=
                       round_half_up(f * n_train), random_state=0)`` of the TRAIN split; val and
                       test are unchanged (R8)
      -> labels        sc35 / sc35b / sc35c: the sorted folder names of the train split; sc11:
                       the ten keywords sorted (0..9) then ``unknown`` (10), no synthetic silence
      -> log-mel       ``spectro`` (decode, fix_length, log-mel, per-mel z-score on train stats)

The four rows share one archive but, under the registry's one-raw-dir-per-slug contract, each
has its own ``raw/speechcommands/<slug>/``; ``fetch_sc`` fills a later slug from an installed
sibling by hard links (no second download, no second copy on disk), and the registry's TOFU hash
of each directory proves they are the same bytes.

Index space. A dataset's index files address *its own rows* in sorted-path order: for ``sc35``
and ``sc11`` that is all 105,829 clips; for ``sc35b`` / ``sc35c`` only the clips that survive
the subsample (their train rows plus all val and test rows), because the registry requires the
three index files to partition ``range(n_total)``.
"""

import os
import tarfile
import urllib.parse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np
from sklearn.model_selection import train_test_split

from jepa_mu.data import spectro
from jepa_mu.data.download import downloads_dir, fetch_url
from jepa_mu.data.registry import DatasetEntry, IntegrityError, register
from jepa_mu.utils.numeric import round_half_up

# torchaudio's own table (torchaudio.datasets.speechcommands._CHECKSUMS) pins this digest for the
# v0.02 archive; the object is served from the official download.tensorflow.org GCS bucket.
SC_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SC_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
SC_MAX_BYTES = 12 * 2**30  # tar-bomb guard; the archive holds ~3.8 GB
BACKGROUND_DIR = "_background_noise_"
VAL_LIST, TEST_LIST = "validation_list.txt", "testing_list.txt"
# 03 §1b.5 / Warden arXiv:1804.03209 §7.1, already in alphabetical order.
KEYWORDS = ("down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes")
UNKNOWN = "unknown"
VAL_TEST_SEED = 0
_LICENSE = (
    "CC-BY-4.0 (stated in the archive's README; re-verified at download). Cite: Warden, "
    "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition, arXiv:1804.03209."
)
_LOADER = "urllib+tarfile (pinned sha256); scipy.io.wavfile decode; torchaudio transforms"


# ------------------------------------------------------------------ fetch


def safe_extract(tar_path: Path, dest: Path, max_bytes: int = SC_MAX_BYTES) -> None:
    """Extract ``tar_path`` into ``dest``; refuse anything that could escape or explode.

    Rejected (``IntegrityError``): absolute names, any ``..`` component, symlinks and hard links
    (the SC archive has none), device/fifo members, and more than ``max_bytes`` of content.
    Every member also passes Python's ``filter="data"`` (belt and braces).
    """
    total = 0
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf:
                name = PurePosixPath(m.name)
                if name.is_absolute() or ".." in name.parts:
                    raise IntegrityError(f"unsafe tar member {m.name!r}: absolute or '..' path")
                if m.issym() or m.islnk():
                    raise IntegrityError(f"unsafe tar member {m.name!r}: link")
                if not (m.isfile() or m.isdir()):
                    raise IntegrityError(f"unsafe tar member {m.name!r}: not a file or directory")
                total += max(m.size, 0)
                if total > max_bytes:
                    raise IntegrityError(f"unsafe archive: more than {max_bytes} bytes of content")
                tf.extract(m, dest, filter="data")
    except tarfile.TarError as e:
        raise IntegrityError(f"unsafe or unreadable archive {tar_path}: {e}") from e


def _link_tree(src: Path, dest: Path) -> None:
    """Mirror ``src`` into ``dest`` with hard links (copy where linking is impossible)."""
    for p in sorted(src.rglob("*")):
        target = dest / p.relative_to(src)
        if p.is_symlink():
            raise IntegrityError(f"{p}: symlink in a raw directory")
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, target)
            except OSError:  # cross-device, or a filesystem without hard links
                target.write_bytes(p.read_bytes())


def fetch_sc(raw_dir: Path, url: str = SC_URL, sha256: str = SC_SHA256) -> None:
    """Fill ``raw_dir`` with the extracted v0.02 archive.

    If another installed SC raw dir sits next to it (``data/raw/speechcommands/<other>/``), mirror
    that instead (hard links: no second copy). Otherwise download the tarball with
    ``download.fetch_url`` into the persistent cache ``<data_root>/downloads/`` (resumable via
    HTTP Range, retried, sha256 pinned; the cache is outside every raw dir, so it is never
    hashed) and extract it from there with ``safe_extract``. The completed tarball stays in the
    cache, so a failed extraction or a later slug does not download again.
    """
    raw_dir = Path(raw_dir)
    for sibling in sorted(raw_dir.parent.iterdir()):
        installed = (sibling / VAL_LIST).is_file() and (sibling / TEST_LIST).is_file()
        if sibling != raw_dir and not sibling.name.startswith(".") and installed:
            _link_tree(sibling, raw_dir)
            return
    name = PurePosixPath(urllib.parse.urlparse(url).path).name
    tarball = fetch_url(url, downloads_dir(raw_dir) / name, sha256=sha256)
    safe_extract(tarball, raw_dir)


# ------------------------------------------------------------------ pure split rules


def list_clips(raw: Path) -> list[str]:
    """Every clip as ``<word>/<file>.wav``, sorted as plain strings (the dataset's row order)."""
    raw = Path(raw)
    clips = [
        f"{d.name}/{p.name}"
        for d in raw.iterdir()
        if d.is_dir() and d.name != BACKGROUND_DIR and not d.name.startswith(".")
        for p in d.glob("*.wav")
        if not p.name.startswith(".")
    ]
    return sorted(clips)


def read_list(raw: Path, name: str) -> list[str]:
    lines = [ln.strip() for ln in (Path(raw) / name).read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln]


def sc_split(clips: list[str], val_list: list[str], test_list: list[str]) -> dict[str, np.ndarray]:
    """Row positions of the official split: val and test from the lists, train = the rest."""
    pos = {c: i for i, c in enumerate(clips)}
    out: dict[str, set[int]] = {}
    for name, listed in (("val", val_list), ("test", test_list)):
        missing = [c for c in listed if c not in pos]
        if missing:
            raise IntegrityError(f"{len(missing)} {name} list entries not in the archive, "
                                 f"e.g. {missing[:3]}")  # fmt: skip
        if len(set(listed)) != len(listed):
            raise IntegrityError(f"duplicate entries in the {name} list")
        out[name] = {pos[c] for c in listed}
    if out["val"] & out["test"]:
        raise IntegrityError(f"{len(out['val'] & out['test'])} clips are in both lists")
    held = out["val"] | out["test"]
    return {
        "train": np.array([i for i in range(len(clips)) if i not in held], dtype=np.int64),
        "val": np.array(sorted(out["val"]), dtype=np.int64),
        "test": np.array(sorted(out["test"]), dtype=np.int64),
    }


def subsample_train(y_train: np.ndarray, frac: float, seed: int = 0) -> np.ndarray:
    """Sorted positions (into ``y_train``) of the SC-B/C stratified subsample (R8).

    ``train_size`` is the integer ``round_half_up(frac * n)`` computed exactly (rhu(42,421.5) =
    42,422); a fractional ``train_size`` would be left to sklearn's own rounding.
    """
    n = len(y_train)
    k = round_half_up(Fraction(str(frac)) * n)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    keep, _ = train_test_split(
        np.arange(n), train_size=k, stratify=y_train, random_state=seed, shuffle=True
    )
    return np.sort(keep).astype(np.int64)


def sc35_label_map(train_words, val_words, test_words) -> dict[str, int]:
    """Sorted folder names of the TRAIN split -> dense index; val/test must be a subset."""
    words = sorted(set(train_words))
    for split, labels in (("val", val_words), ("test", test_words)):
        unseen = sorted(set(labels) - set(words))
        if unseen:
            raise IntegrityError(f"{split} words absent from the train split: {unseen}")
    return {w: i for i, w in enumerate(words)}


def sc11_label_map(words) -> dict[str, int]:
    """03 §1b.5: the ten keywords (alphabetical) get 0..9, every other word is ``unknown`` = 10."""
    present = set(words)
    missing = [k for k in KEYWORDS if k not in present]
    if missing:
        raise IntegrityError(f"keyword(s) {missing} absent from the train split")
    return {w: (KEYWORDS.index(w) if w in KEYWORDS else len(KEYWORDS)) for w in sorted(present)}


# ------------------------------------------------------------------ prep


@dataclass(frozen=True)
class SpeechSpec:
    """One SC pool row. ``view`` is ``"sc35"`` (folder names) or ``"sc11"`` (§1b.5);
    ``train_frac`` < 1 is the R8 stratified train subsample."""

    slug: str
    view: str
    train_frac: float
    published_counts: dict

    def config(self) -> dict:
        return {
            "slug": self.slug,
            "view": self.view,
            "train_frac": str(self.train_frac),
            "published_counts": self.published_counts,
            "keywords": list(KEYWORDS),
            "unknown": UNKNOWN,
            "val_test_seed": VAL_TEST_SEED,
            **spectro.config(),
        }


def _assert_counts(observed: dict, spec: SpeechSpec) -> None:
    for key, want in spec.published_counts.items():
        if observed.get(key) != want:
            raise IntegrityError(
                f"[{spec.slug}] check 2 (published counts): {key} = {observed.get(key)} in raw, "
                f"pre-registered {want} (03 §1b.3). A mismatch aborts; it is never re-pinned."
            )


def prepare_sc(raw_dir: Path, out_dir: Path, spec: SpeechSpec, workers: int | None = None) -> None:
    """Build every file of the registry's ``prep`` contract for one SC row."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    clips = list_clips(raw_dir)
    split = sc_split(clips, read_list(raw_dir, VAL_LIST), read_list(raw_dir, TEST_LIST))
    if spec.view not in ("sc35", "sc11"):
        raise ValueError(f"unknown SC view {spec.view!r}")
    words = np.array([c.split("/")[0] for c in clips])
    lmap35 = sc35_label_map(words[split["train"]], words[split["val"]], words[split["test"]])
    lmap = lmap35 if spec.view == "sc35" else sc11_label_map(words[split["train"]])
    y_full = np.array([lmap[w] for w in words], dtype=np.int64)
    train = split["train"]
    if spec.train_frac < 1:
        train = train[subsample_train(y_full[train], spec.train_frac, seed=0)]
    observed = {
        "clips": len(clips),
        "train": int(split["train"].size),
        "val": int(split["val"].size),
        "test": int(split["test"].size),
        "words": len(set(words.tolist())),
        "classes": len(set(lmap.values())),
        "sample_rate": spectro.SAMPLE_RATE,  # every decoded clip is asserted to be 16 kHz
        "length": spectro.N_SAMPLES,
        # rows each split really gets after the R8 subsample (03 §1b.3: 42,422 / 21,211 ...)
        "split_clips": {
            "train": int(train.size), "val": int(split["val"].size), "test": int(split["test"].size),
        },
    }  # fmt: skip
    _assert_counts(observed, spec)  # before anything is decoded or written
    rows = np.sort(np.concatenate([train, split["val"], split["test"]]))
    x, lengths = spectro.compute_logmels([raw_dir / clips[i] for i in rows], 16_000, workers)
    indices = {
        name: np.searchsorted(rows, idx).astype(np.int64)
        for name, idx in (("train", train), ("val", split["val"]), ("test", split["test"]))
    }
    extra = {
        "label_map": lmap,
        "train_frac": str(spec.train_frac),
        "n_train_before_subsample": int(split["train"].size),
        **spectro.length_tallies(lengths),
    }
    spectro.write_audio_outputs(
        out_dir, x=x, y=y_full[rows], indices=indices, observed=observed, extra=extra
    )


def _counts(classes: int, train_kept: int) -> dict:
    """Pre-registered counts (03 §1b.3). ``split_clips`` is what each split holds after R8."""
    return {
        "clips": 105_829, "train": 84_843, "val": 9_981, "test": 11_005, "words": 35,
        "classes": classes, "sample_rate": 16_000, "length": 16_000,
        "split_clips": {"train": train_kept, "val": 9_981, "test": 11_005},
    }  # fmt: skip


# slug -> (spec, role, slot, display name)
POOL = {
    "sc35": SpeechSpec("sc35", "sc35", 1.0, _counts(35, 84_843)),
    "sc35b": SpeechSpec("sc35b", "sc35", 0.5, _counts(35, 42_422)),  # rhu(42,421.5)
    "sc35c": SpeechSpec("sc35c", "sc35", 0.25, _counts(35, 21_211)),  # rhu(21,210.75)
    "sc11": SpeechSpec("sc11", "sc11", 1.0, _counts(11, 84_843)),
}
_META = {
    "sc35": ("primary", "AU-1", "SpeechCommands v0.02, 35 classes (SC-A)"),
    "sc35b": ("alternate", "AU-alt", "SpeechCommands v0.02, SC-B (50% train subsample)"),
    "sc35c": ("alternate", "AU-alt", "SpeechCommands v0.02, SC-C (25% train subsample)"),
    "sc11": ("alternate", "AU-alt", "SpeechCommands v0.02, 11-class view"),
}


def prep_sc35(raw_dir: Path, out_dir: Path) -> None:
    prepare_sc(raw_dir, out_dir, POOL["sc35"])


def prep_sc35b(raw_dir: Path, out_dir: Path) -> None:
    prepare_sc(raw_dir, out_dir, POOL["sc35b"])


def prep_sc35c(raw_dir: Path, out_dir: Path) -> None:
    prepare_sc(raw_dir, out_dir, POOL["sc35c"])


def prep_sc11(raw_dir: Path, out_dir: Path) -> None:
    prepare_sc(raw_dir, out_dir, POOL["sc11"])


_PREPS = {slug: globals()[f"prep_{slug}"] for slug in POOL}

ENTRIES = tuple(
    register(
        DatasetEntry(
            slug=slug,
            domain="audio",
            role=_META[slug][0],
            fetch=fetch_sc,
            prep=_PREPS[slug],
            published_counts=dict(spec.published_counts),
            prep_config=spec.config(),
            meta={
                "name": _META[slug][2],
                "slot": _META[slug][1],
                "source_url": SC_URL,
                "loader": _LOADER,
                "license_note": _LICENSE,
            },
            raw_subdir=f"speechcommands/{slug}",
        )
    )
    for slug, spec in POOL.items()
)
