"""Shared audio preprocessing: WAV decode -> 16 kHz -> 1 s -> log-mel -> per-mel z-score (03 §3.2).

``speech.py`` and ``audiomnist.py`` only declare *which* clips form a dataset and how it is
split. Everything that decides the processed bytes of the spectrogram lives here, once:

    WAV (raw/)           ``scipy.io.wavfile.read``, int16 mono, scaled by 1/32768. Never
                         ``torchaudio.load`` (needs TorchCodec, which we do not install; 06 §1.2)
      -> resample        48 kHz -> 16 kHz with ``torchaudio.transforms.Resample(48000, 16000)``
                         (AudioMNIST only; SC is natively 16 kHz and any other rate aborts)
      -> fix_length      exactly 16,000 samples: right zero-pad, or centre-crop with offset
                         (len - n) // 2
      -> logmel          ``MelSpectrogram(16000, n_fft=1024, win_length=1024, hop_length=512,
                         n_mels=32, f_min=0, f_max=8000, power=2)``, then ``log(mel + 1e-6)``
                         -> (32 mel, 32 frames) float32
      -> z-score         per mel bin, mean/std over the TRAIN split's clips and frames only,
                         ddof = 0, ``(x - mean) / (std + 1e-8)`` (same convention as Task 7's
                         ``znorm``), stored as float16

Determinism. The mu predictions are computed from the train split of these arrays and then
frozen, so the bytes must not depend on the machine's thread count or on which clips share a
batch: (i) every clip is transformed on its own (a batch of one) in a worker running one torch
thread, so BLAS/FFT blocking cannot change with batch composition (``sc35b`` is a subset of
``sc35`` and must see identical log-mels); (ii) ``ProcessPoolExecutor.map`` returns results in
input order, and inputs are sorted paths. ``rebuild --check`` on the real data is the proof.

Torch and torchaudio are imported lazily inside functions: importing this module (it is a
``registry.HELPER_MODULES`` member, imported by every ``prep_version``) must not pull torch
into the mu core or into the time-series loaders.

Editing this module re-versions *every* dataset (03 §7 rule ii), which is the point.
"""

import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from jepa_mu.data.io import write_npz
from jepa_mu.data.registry import (
    MANIFEST_EXTRA,
    MEDPROBE_K,
    MU_SUBSAMPLE_K,
    OBSERVED_COUNTS,
    IntegrityError,
)
from jepa_mu.data.splits import subset, write_index_file
from jepa_mu.utils.hashing import canonical_json

SAMPLE_RATE = 16_000
N_SAMPLES = 16_000
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 512
N_MELS = 32
F_MIN = 0.0
F_MAX = 8000.0
POWER = 2.0
# Every MelSpectrogram argument, explicit: the frozen inputs must not ride on library defaults
# (06 §1.2 pins torchaudio, but a default can still change meaning between versions). This dict
# is both what the transform is built from and what ``config()`` reports. The window is
# ``torch.hann_window`` (periodic), passed as ``window_fn`` at construction. ``onesided`` is
# omitted on purpose: torchaudio 2.11 deprecates it ("no influence on the behavior").
MEL_KWARGS = {
    "sample_rate": SAMPLE_RATE,
    "n_fft": N_FFT,
    "win_length": WIN_LENGTH,
    "hop_length": HOP_LENGTH,
    "f_min": F_MIN,
    "f_max": F_MAX,
    "pad": 0,
    "n_mels": N_MELS,
    "power": POWER,
    "normalized": False,
    "wkwargs": None,
    "center": True,
    "pad_mode": "reflect",
    "norm": None,
    "mel_scale": "htk",
}
WINDOW_FN_NAME = "torch.hann_window(periodic=True)"
LOG_EPS = 1e-6  # log(mel + LOG_EPS)
NORM_EPS = 1e-8  # (x - mean) / (std + NORM_EPS), 03 §3.1 convention
SEED = 0
STATS_CHUNK = 4096  # rows per chunk of the float64 statistics (fixed, so sums are reproducible)
MAX_WORKERS = 16
# 03 §8.2 check 4: log-mel values must be plausible. The floor is log(0 + 1e-6); the ceiling is
# far above any int16-scaled clip (power <= (sum of |window| * 1)^2 ~ 2.6e5 -> log ~ 12.5).
LOG_MEL_MIN = float(np.log(np.float32(LOG_EPS))) - 1e-3
LOG_MEL_MAX = 20.0

_STATE: dict = {}


def config() -> dict:
    """What joins the function and module source in ``prep_version`` (03 §7 rule ii)."""
    return {
        "sample_rate": SAMPLE_RATE,
        "n_samples": N_SAMPLES,
        "mel": {**MEL_KWARGS, "window_fn": WINDOW_FN_NAME},
        "log_eps": LOG_EPS,
        "zscore": {"ddof": 0, "epsilon": NORM_EPS, "epsilon_placement": "std+epsilon"},
        "storage": "float16",
        "decode": "scipy.io.wavfile int16 / 32768",
        "seed": SEED,
        "medprobe_k": MEDPROBE_K,
        "mu_subsample_k": MU_SUBSAMPLE_K,
    }


# ------------------------------------------------------------------ pure numeric pieces


def fix_length(w: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """Exactly ``n`` samples along the last axis: right zero-pad, or centre-crop.

    A clip of length L > n keeps ``w[(L - n) // 2 : (L - n) // 2 + n]`` (03 §3.2: "longer clips
    center-cropped"). Shorter clips keep their start and get zeros at the end.
    """
    w = np.asarray(w)
    length = w.shape[-1]
    if length == n:
        return w
    if length < n:
        pad = [(0, 0)] * (w.ndim - 1) + [(0, n - length)]
        return np.pad(w, pad)
    start = (length - n) // 2
    return w[..., start : start + n]


def _pin_threads() -> None:
    import torch

    torch.set_num_threads(1)


def _mel_transform():
    if "mel" not in _STATE:
        import torch
        import torchaudio

        _STATE["mel"] = torchaudio.transforms.MelSpectrogram(
            **MEL_KWARGS, window_fn=torch.hann_window
        )
    return _STATE["mel"]


def _resampler(src_rate: int):
    key = ("resample", src_rate)
    if key not in _STATE:
        import torchaudio

        _STATE[key] = torchaudio.transforms.Resample(src_rate, SAMPLE_RATE)
    return _STATE[key]


def logmel(wave16k: np.ndarray) -> np.ndarray:
    """(n, 16000) float32 -> (n, 32, 32) float32 ``log(mel + 1e-6)`` with the 03 §3.2 parameters.

    Rows are transformed one at a time, so a row's bytes never depend on its batch neighbours.
    """
    import torch

    w = np.ascontiguousarray(wave16k, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != N_SAMPLES:
        raise ValueError(f"logmel expects shape (n, {N_SAMPLES}), got {w.shape}")
    _pin_threads()
    mel = _mel_transform()
    out = np.empty((w.shape[0], N_MELS, 32), dtype=np.float32)
    with torch.no_grad():
        for i in range(w.shape[0]):
            spec = mel(torch.from_numpy(w[i : i + 1]))
            out[i] = torch.log(spec + LOG_EPS)[0].numpy()
    return out


def train_stats(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-mel-bin mean and std (ddof = 0) over train clips and frames, float64, shape (32,)."""
    n = x_train.shape[0] * x_train.shape[2]
    if n == 0:
        raise IntegrityError("train_stats: empty train split")
    mean = x_train.sum(axis=(0, 2), dtype=np.float64) / n
    sq = np.zeros(x_train.shape[1], dtype=np.float64)
    for i in range(0, x_train.shape[0], STATS_CHUNK):
        d = x_train[i : i + STATS_CHUNK].astype(np.float64) - mean[None, :, None]
        sq += (d * d).sum(axis=(0, 2))
    return mean, np.sqrt(sq / n)


def zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """``(x - mean) / (std + 1e-8)`` per mel bin, computed in float64, stored as float16."""
    z = (x.astype(np.float64) - mean[None, :, None]) / (std[None, :, None] + NORM_EPS)
    return z.astype(np.float16)


# ------------------------------------------------------------------ decode + parallel map


def decode_wav(path: str | Path) -> tuple[int, np.ndarray]:
    """``(sample_rate, float32 mono samples in [-1, 1))`` of an int16 PCM WAV.

    ``scipy.io.wavfile.read`` then ``/ 32768``: the same floats as
    ``torchaudio.load(normalize=True)`` for int16 PCM, without TorchCodec (06 §1.2).
    """
    rate, data = wavfile.read(path)
    if data.ndim != 1:
        raise IntegrityError(f"{path}: expected mono audio, got shape {data.shape}")
    if data.dtype != np.int16:
        raise IntegrityError(f"{path}: expected int16 PCM, got {data.dtype}")
    return int(rate), data.astype(np.float32) / 32768.0


def _clip_job(job: tuple[str, int]) -> tuple[np.ndarray, int]:
    """Worker: decode one clip, resample to 16 kHz, fix the length, log-mel.

    Returns ``(logmel (32, 32) float32, number of samples at 16 kHz before fix_length)``.
    """
    import torch

    path, src_rate = job
    rate, w = decode_wav(path)
    if rate != src_rate:
        raise IntegrityError(f"{path}: sample rate {rate}, expected {src_rate}")
    _pin_threads()
    if src_rate != SAMPLE_RATE:
        with torch.no_grad():
            w = _resampler(src_rate)(torch.from_numpy(w)[None])[0].numpy()
    n_16k = int(w.shape[0])
    return logmel(fix_length(w)[None])[0], n_16k


def _init_worker() -> None:
    _pin_threads()


def compute_logmels(
    paths: Sequence[str | Path], src_rate: int, workers: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Log-mels of ``paths`` in the given order: ``((n, 32, 32) float32, (n,) int64 lengths)``.

    ``workers = 1`` runs in-process; otherwise a spawn-context ``ProcessPoolExecutor.map``
    (ordered) with one torch thread per worker. The result is identical either way.
    """
    jobs = [(str(p), int(src_rate)) for p in paths]
    if workers is None:
        workers = min(os.cpu_count() or 1, MAX_WORKERS)
    if workers <= 1 or len(jobs) < 2:
        results = [_clip_job(j) for j in jobs]
    else:
        chunk = max(1, min(256, len(jobs) // (workers * 4)))
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
        ) as pool:
            results = list(pool.map(_clip_job, jobs, chunksize=chunk))
    x = np.empty((len(jobs), N_MELS, 32), dtype=np.float32)
    lengths = np.empty(len(jobs), dtype=np.int64)
    for i, (spec, n) in enumerate(results):
        x[i], lengths[i] = spec, n
    return x, lengths


def length_tallies(lengths: np.ndarray) -> dict:
    """How many clips were zero-padded / centre-cropped by ``fix_length`` (manifest provenance)."""
    return {
        "n_zero_padded": int((lengths < N_SAMPLES).sum()),
        "n_cropped": int((lengths > N_SAMPLES).sum()),
    }


# ------------------------------------------------------------------ the processed/ files


def write_audio_outputs(
    out_dir: Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    indices: dict[str, np.ndarray],
    observed: dict,
    extra: dict,
) -> None:
    """Write every file of the registry's ``prep`` contract for one audio dataset.

    ``x`` holds the un-normalised log-mel of all rows of the dataset (float32, (N, 32, 32)),
    ``y`` their dense int64 labels, ``indices`` the sorted row positions of each split. The
    normalisation statistics come from ``x[train]`` alone (03 §0).
    """
    out_dir = Path(out_dir)
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[1:] != (N_MELS, 32):
        raise IntegrityError(f"log-mel array has dtype/shape {x.dtype}{x.shape}")
    if not np.isfinite(x).all() or x.min() < LOG_MEL_MIN or x.max() > LOG_MEL_MAX:
        raise IntegrityError(
            f"log-mel values outside the plausible range [{LOG_MEL_MIN:.2f}, {LOG_MEL_MAX}]: "
            f"min {x.min()}, max {x.max()}"
        )
    seed = SEED
    mean, std = train_stats(x[indices["train"]])
    z = zscore(x, mean, std)
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        idx = indices[name]
        write_npz(out_dir / f"{name}.npz", x=z[idx], y=y[idx])
        write_index_file(out_dir / "splits" / f"{name}.json", idx, seed=seed)
    n_fit = len(indices["train"])
    write_index_file(out_dir / "medprobe.json", subset(n_fit, MEDPROBE_K, seed), seed=seed)
    write_index_file(out_dir / "mu_subsample.json", subset(n_fit, MU_SUBSAMPLE_K, seed), seed=seed)
    stats = {
        "kind": "per-mel-bin z-score with train-split statistics (clips and frames pooled)",
        "ddof": 0,
        "epsilon": NORM_EPS,
        "epsilon_placement": "(x - mean) / (std + epsilon)",
        "log_eps": LOG_EPS,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    (out_dir / "norm_stats.json").write_text(canonical_json(stats), encoding="utf-8")
    (out_dir / OBSERVED_COUNTS).write_text(canonical_json(observed), encoding="utf-8")
    (out_dir / MANIFEST_EXTRA).write_text(canonical_json(extra), encoding="utf-8")
