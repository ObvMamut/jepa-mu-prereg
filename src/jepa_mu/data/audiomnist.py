"""AudioMNIST pool row ``audiomnist`` (03 §1b.2 row 5, §2.2, §3.2).

    GitHub repo at the commit recorded at P0 -> raw/audiomnist/{data/<spk>/<d>_<spk>_<rep>.wav,
                                                                 LICENSE, SOURCE_COMMIT, ...}
      -> speaker split   sorted speaker ids -> ``default_rng(0).permutation`` -> first 12 test,
                         next 8 val, remaining 40 train (speaker-disjoint; 6,000 / 4,000 / 20,000
                         clips). Label = the digit in the filename.
      -> log-mel         ``spectro`` with the 48 kHz -> 16 kHz ``Resample`` step

Resumability. None exists for this repo: GitHub's archive endpoints (``codeload.github.com``
tar.gz and zip, via ``/archive/<sha>``) answer a ``Range`` request with a plain ``200`` and no
``Content-Length`` (measured 2026-11-09), and ``git fetch`` cannot resume a pack. So the git
fetch stays, is retried up to ``FETCH_ATTEMPTS`` times, and every attempt restarts from zero
(~970 MB). ``raw.githubusercontent.com`` does honour ``Range`` per file, which would allow a
file-by-file fetch of the 30,000 clips at the pinned sha; that is the fallback if the git fetch
proves impractical on the link.

Provenance. 03 §2.2 pins "the commit downloaded at P0, recorded in the manifest". ``fetch`` takes
the commit from an existing manifest if there is one (a re-download on a fresh checkout must get
the same bytes), else from the upstream default-branch HEAD, fetches exactly that commit
(``git init`` + ``git fetch --depth 1 origin <sha>``), verifies ``HEAD`` equals it, and writes it
to ``SOURCE_COMMIT`` in the raw tree. ``.git`` is *not* part of raw/: it is deleted after the
verification, because pack files are not byte-reproducible; the hashed raw tree is the checked-out
working tree, and ``prep`` copies ``SOURCE_COMMIT`` and the LICENSE file's sha256 into the
manifest (``source_commit``, ``license_sha256``).
"""

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from jepa_mu.data import spectro
from jepa_mu.data.registry import DatasetEntry, IntegrityError, register
from jepa_mu.utils.hashing import sha256_file

REPO_URL = "https://github.com/soerenab/AudioMNIST"
SOURCE_COMMIT_FILE = "SOURCE_COMMIT"
SPEAKERS = 60
SPLIT_SPEAKERS = {"test": 12, "val": 8, "train": 40}  # 03 §2.2
SRC_RATE = 48_000
PUBLISHED_COUNTS = {
    "clips": 30_000, "speakers": 60, "clips_per_speaker": 500, "sample_rate": SRC_RATE,
    "length": 16_000, "classes": 10,
    "split_clips": {"train": 20_000, "val": 4_000, "test": 6_000},  # 03 §2.2: 40 / 8 / 12 speakers
}  # fmt: skip
FETCH_ATTEMPTS = 3
FETCH_BACKOFF = 5.0  # seconds, times the attempt number
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": os.devnull}


# ------------------------------------------------------------------ fetch


def _git(*args: str, cwd: Path | None = None) -> str:
    r = subprocess.run(
        ["git", "-c", "core.autocrlf=false", *args],
        cwd=cwd, env={**os.environ, **_GIT_ENV}, check=False, capture_output=True, text=True,
    )  # fmt: skip
    if r.returncode:
        raise IntegrityError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def _pinned_commit(raw_dir: Path) -> str | None:
    """The commit already recorded in this dataset's manifest, if any (``raw_dir`` is the
    registry's partial dir ``<data_root>/raw/.<name>.partial``)."""
    path = Path(raw_dir).parent.parent / "manifests" / "audiomnist.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("source_commit")


def fetch_audiomnist(raw_dir: Path, repo_url: str = REPO_URL, commit: str | None = None) -> None:
    """Fetch one commit of the AudioMNIST repo into ``raw_dir`` (see the module docstring)."""
    raw_dir = Path(raw_dir)
    commit = commit or _pinned_commit(raw_dir) or _git("ls-remote", repo_url, "HEAD").split()[0]
    if not _SHA_RE.fullmatch(commit):
        raise IntegrityError(f"{commit!r} is not a full 40-hex commit sha")
    _git("init", "-q", cwd=raw_dir)
    _git("remote", "add", "origin", repo_url, cwd=raw_dir)
    for attempt in range(1, FETCH_ATTEMPTS + 1):  # git cannot resume: a retry restarts the pack
        try:
            _git("fetch", "-q", "--depth", "1", "origin", commit, cwd=raw_dir)
            break
        except IntegrityError:
            if attempt == FETCH_ATTEMPTS:
                raise
            time.sleep(FETCH_BACKOFF * attempt)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=raw_dir)
    head = _git("rev-parse", "HEAD", cwd=raw_dir)
    if head != commit:
        raise IntegrityError(f"checked out {head}, asked for {commit}")
    shutil.rmtree(raw_dir / ".git")
    links = [p for p in raw_dir.rglob("*") if p.is_symlink()]
    if links:
        raise IntegrityError(f"symlink(s) in the repository: {[str(p) for p in links[:3]]}")
    (raw_dir / SOURCE_COMMIT_FILE).write_text(commit + "\n", encoding="ascii")


# ------------------------------------------------------------------ split


def speaker_split(speaker_ids) -> dict[str, list[str]]:
    """Speaker-disjoint split: sorted ids, ``default_rng(0).permutation``, 12 test / 8 val / 40 train."""
    ids = sorted(set(speaker_ids))
    if len(ids) != SPEAKERS:
        raise IntegrityError(f"expected {SPEAKERS} speakers, found {len(ids)}")
    shuffled = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))]
    n_test, n_val = SPLIT_SPEAKERS["test"], SPLIT_SPEAKERS["val"]
    return {
        "test": sorted(shuffled[:n_test]),
        "val": sorted(shuffled[n_test : n_test + n_val]),
        "train": sorted(shuffled[n_test + n_val :]),
    }


# ------------------------------------------------------------------ prep


def _parse(clip: str) -> tuple[str, int]:
    """``data/<spk>/<digit>_<spk>_<rep>.wav`` -> ``(speaker, digit)``; the folder must agree."""
    _, folder, name = clip.split("/")
    digit, speaker, _rep = Path(name).stem.split("_")
    if speaker != folder:
        raise IntegrityError(f"{clip}: speaker {speaker!r} in the filename, folder {folder!r}")
    if not (digit.isdigit() and len(digit) == 1):
        raise IntegrityError(f"{clip}: digit {digit!r} is not 0-9")
    return speaker, int(digit)


def _license_file(raw: Path) -> Path:
    found = sorted(p for p in raw.iterdir() if p.is_file() and p.name.upper().startswith("LICENSE"))
    if not found:
        raise IntegrityError(f"no LICENSE file in {raw}: the licence must be recorded (03 §2.2)")
    return found[0]


def prepare_audiomnist(
    raw_dir: Path, out_dir: Path, published_counts: dict | None = None, workers: int | None = None
) -> None:
    """Build every file of the registry's ``prep`` contract for AudioMNIST."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    want = PUBLISHED_COUNTS if published_counts is None else published_counts
    clips = sorted(p.relative_to(raw_dir).as_posix() for p in raw_dir.glob("data/*/*.wav"))
    parsed = [_parse(c) for c in clips]
    speakers = [s for s, _ in parsed]
    digits = np.array([d for _, d in parsed], dtype=np.int64)
    per_speaker = {n for n in (speakers.count(s) for s in set(speakers))}
    if len(per_speaker) > 1:
        raise IntegrityError(f"clips per speaker are not uniform: {sorted(per_speaker)}")
    split = speaker_split(speakers)
    spk_arr = np.array(speakers)
    indices = {name: np.flatnonzero(np.isin(spk_arr, ids)) for name, ids in split.items()}
    observed = {
        "clips": len(clips),
        "speakers": len(set(speakers)),
        "clips_per_speaker": per_speaker.pop() if per_speaker else 0,
        "sample_rate": SRC_RATE,  # every decoded clip is asserted to be 48 kHz
        "length": spectro.N_SAMPLES,
        "classes": int(np.unique(digits).size),
        "split_clips": {name: int(idx.size) for name, idx in indices.items()},  # 20k / 4k / 6k
    }
    for key, value in want.items():
        if observed[key] != value:
            raise IntegrityError(
                f"[audiomnist] check 2 (published counts): {key} = {observed[key]} in raw, "
                f"pre-registered {value} (03 §1b.3). A mismatch aborts; it is never re-pinned."
            )
    commit = (raw_dir / SOURCE_COMMIT_FILE).read_text(encoding="ascii").strip()
    if not _SHA_RE.fullmatch(commit):
        raise IntegrityError(f"{SOURCE_COMMIT_FILE} does not hold a 40-hex commit: {commit!r}")
    licence = _license_file(raw_dir)

    x, lengths = spectro.compute_logmels([raw_dir / c for c in clips], SRC_RATE, workers)
    extra = {
        "label_map": {str(d): d for d in range(10)},
        "source_repo": REPO_URL,
        "source_commit": commit,
        "license_file": licence.name,
        "license_sha256": sha256_file(licence),
        "speakers": split,
        **spectro.length_tallies(lengths),
    }
    spectro.write_audio_outputs(
        out_dir, x=x, y=digits, indices=indices, observed=observed, extra=extra
    )


def prep_audiomnist(raw_dir: Path, out_dir: Path) -> None:
    prepare_audiomnist(raw_dir, out_dir)


ENTRIES = (
    register(
        DatasetEntry(
            slug="audiomnist",
            domain="audio",
            role="primary",
            fetch=fetch_audiomnist,
            prep=prep_audiomnist,
            published_counts=dict(PUBLISHED_COUNTS),
            prep_config={
                "published_counts": PUBLISHED_COUNTS,
                "speaker_split": SPLIT_SPEAKERS,
                "split_seed": 0,
                "src_rate": SRC_RATE,
                **spectro.config(),
            },
            meta={
                "name": "AudioMNIST",
                "slot": "AU-2",
                "source_url": REPO_URL,
                "loader": "git fetch --depth 1 <commit>; scipy.io.wavfile; torchaudio Resample",
                "license_note": "see license_file / license_sha256 / source_commit in this "
                "manifest (identity re-verified at download, 03 §2.2)",
            },
            raw_subdir="audiomnist",
        )
    ),
)
