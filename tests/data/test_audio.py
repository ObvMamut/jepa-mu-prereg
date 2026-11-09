"""Task 8: audio loaders and the log-mel cache (03 §1b, §2.2, §3.2; 06 §1.2).

No network and no real audio: WAVs are generated noise written with ``scipy.io.wavfile``, laid
out like the SpeechCommands tarball (``<word>/<hash>_nohash_<n>.wav`` + the two list files) and
like the AudioMNIST repo (``data/<speaker>/<digit>_<speaker>_<rep>.wav``, 60 speakers).
"""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from jepa_mu.data import audiomnist, registry, spectro, speech
from jepa_mu.data.registry import (
    DatasetEntry,
    IntegrityError,
    build_processed,
    load_split,
    read_manifest,
    rebuild_check,
    verify,
)
from jepa_mu.data.spectro import fix_length, logmel
from jepa_mu.data.speech import SpeechSpec, prepare_sc
from jepa_mu.utils.hashing import canonical_json

# ------------------------------------------------------------------ the log-mel function


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def test_frame_count_32():
    x = logmel(np.zeros((3, 16000), dtype=np.float32))
    assert x.shape == (3, 32, 32) and x.dtype == np.float32
    # silence: every mel bin is log(0 + 1e-6)
    assert np.allclose(x, np.log(np.float32(1e-6)), rtol=0, atol=1e-6)


def test_sine_peak_bin():
    """A 1 kHz tone peaks in the mel filter whose HTK centre is nearest to 1 kHz.

    The 34 filter edge points are equally spaced on the HTK mel scale between 0 and 8 kHz;
    filter i peaks at point i + 1.
    """
    t = np.arange(16000) / 16000.0
    wave = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)[None]
    spec = logmel(wave)[0]  # (mel, frame)
    points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), 34)
    centres = points[1:-1]  # one per filter
    expected = int(np.argmin(np.abs(centres - _hz_to_mel(1000.0))))
    # interior frames only: the first and last frames see reflect padding
    assert int(np.argmax(spec[:, 2:-2].mean(axis=1))) == expected


def test_fix_length_pad_and_crop():
    w = np.arange(1, 6, dtype=np.float32)
    padded = fix_length(w, 8)
    assert padded.tolist() == [1, 2, 3, 4, 5, 0, 0, 0]  # right zero-pad
    assert fix_length(w, 5).tolist() == w.tolist()
    # centre crop with offset (len - n) // 2
    assert fix_length(np.arange(10, dtype=np.float32), 4).tolist() == [3, 4, 5, 6]
    assert fix_length(np.arange(11, dtype=np.float32), 4).tolist() == [3, 4, 5, 6]  # 7//2 = 3
    assert fix_length(np.arange(16001, dtype=np.float32)).shape == (16000,)
    assert fix_length(np.arange(5, dtype=np.float32)).shape == (16000,)


def test_float16_roundtrip_tolerance():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 3.0, size=(50, 32, 32)).astype(np.float32)
    mean, std = spectro.train_stats(x)
    z32 = (x - mean[None, :, None]) / (std[None, :, None] + 1e-8)
    z16 = spectro.zscore(x, mean, std)
    assert z16.dtype == np.float16
    err = np.abs(z16.astype(np.float64) - z32)
    assert (err <= 2.0**-11 * np.abs(z32) + 2.0**-24 + 1e-6).all()


def test_train_stats_are_ddof0_float64_per_mel_bin():
    rng = np.random.default_rng(5)
    x = rng.normal(2.0, 3.0, size=(7, 32, 32)).astype(np.float32)
    mean, std = spectro.train_stats(x)
    assert mean.shape == std.shape == (32,) and mean.dtype == std.dtype == np.float64
    x64 = x.astype(np.float64)
    assert np.allclose(mean, x64.mean(axis=(0, 2)), rtol=0, atol=1e-12)
    assert np.allclose(std, x64.std(axis=(0, 2), ddof=0), rtol=0, atol=1e-12)


def test_zscore_epsilon_is_added_to_std():
    x = np.zeros((2, 32, 32), dtype=np.float32)
    x[1] = 1e-8  # per-bin std = 0.5e-8 around the mean 0.5e-8
    mean, std = spectro.train_stats(x)
    z = spectro.zscore(x, mean, std)
    assert np.allclose(z[1].astype(np.float64), (0.5e-8) / (0.5e-8 + 1e-8), atol=1e-3)


def test_logmel_matches_torchaudio():
    import torch
    import torchaudio

    rng = np.random.default_rng(1)
    wave = rng.normal(0, 0.1, size=(4, 16000)).astype(np.float32)
    ref = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, win_length=1024, hop_length=512, n_mels=32,
        f_min=0.0, f_max=8000.0, power=2.0,
    )  # fmt: skip
    expected = torch.log(ref(torch.from_numpy(wave)) + 1e-6).numpy()
    assert np.allclose(logmel(wave), expected, rtol=1e-4, atol=1e-4)


def _numpy_logmel(w: np.ndarray) -> np.ndarray:
    """Independent float64 reference: periodic Hann, centre reflect pad, HTK mel, norm=None."""
    n_fft, hop, n_mels, sr = 1024, 512, 32, 16000
    x = np.pad(w.astype(np.float64), n_fft // 2, mode="reflect")
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # periodic (not symmetric)
    n_frames = 1 + (len(x) - n_fft) // hop
    frames = np.stack([x[i * hop : i * hop + n_fft] * window for i in range(n_frames)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # (frames, 513)
    freqs = np.linspace(0.0, sr / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)  # inverse of the HTK formula
    fb = np.zeros((len(freqs), n_mels))
    for i in range(n_mels):
        lo, mid, hi = hz_pts[i : i + 3]
        fb[:, i] = np.clip(
            np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None
        )
    return np.log(power @ fb + 1e-6).T  # (mel, frames)


def test_logmel_matches_an_independent_numpy_reference():
    rng = np.random.default_rng(6)
    t = np.arange(16000) / 16000.0
    wave = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * rng.normal(size=16000)).astype(np.float32)
    got = logmel(wave[None])[0]
    ref = _numpy_logmel(wave)
    assert got.shape == ref.shape == (32, 32)
    assert np.abs(got - ref).max() < 1e-4  # float32 transform vs float64 reference (~3e-6)


def test_every_mel_argument_is_explicit_and_config_reports_it():
    """Frozen inputs must not ride on library defaults (spectro.MEL_KWARGS is the one source)."""
    import torch

    mel = spectro._mel_transform()
    kw = spectro.MEL_KWARGS
    assert set(kw) == {
        "sample_rate", "n_fft", "win_length", "hop_length", "f_min", "f_max", "pad", "n_mels",
        "power", "normalized", "wkwargs", "center", "pad_mode", "norm", "mel_scale",
    }  # fmt: skip
    spec = mel.spectrogram
    assert (spec.n_fft, spec.win_length, spec.hop_length) == (1024, 1024, 512)
    assert (spec.pad, spec.power, spec.normalized, spec.center) == (0, 2.0, False, True)
    assert spec.pad_mode == "reflect"
    assert torch.equal(spec.window, torch.hann_window(1024, periodic=True))
    assert mel.mel_scale.norm is None and mel.mel_scale.n_mels == 32
    assert (mel.mel_scale.f_min, mel.mel_scale.f_max) == (0.0, 8000.0)
    cfg = spectro.config()["mel"]
    assert cfg == {**kw, "window_fn": "torch.hann_window(periodic=True)"}


def test_logmel_rejects_wrong_shape():
    with pytest.raises(ValueError, match="16000"):
        logmel(np.zeros((2, 15999), dtype=np.float32))


def test_logmel_is_row_independent_bitwise():
    """The cache must not depend on which clips share a batch (sc35b is a subset of sc35)."""
    rng = np.random.default_rng(2)
    wave = rng.normal(0, 0.1, size=(7, 16000)).astype(np.float32)
    assert np.array_equal(logmel(wave)[3], logmel(wave[3:4])[0])
    assert np.array_equal(logmel(wave)[:5], logmel(wave[:5]))


# ------------------------------------------------------------------ WAV decoding


def write_wav(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, samples)


def test_decode_wav_scales_int16_by_1_over_32768(tmp_path):
    pcm = np.array([0, 1, -1, 32767, -32768, 1234], dtype=np.int16)
    write_wav(tmp_path / "a.wav", pcm, 16000)
    rate, w = spectro.decode_wav(tmp_path / "a.wav")
    assert rate == 16000 and w.dtype == np.float32
    assert np.array_equal(w, pcm.astype(np.float32) / 32768.0)


def test_decode_wav_rejects_non_int16_and_stereo(tmp_path):
    write_wav(tmp_path / "f.wav", np.zeros(10, dtype=np.float32))
    with pytest.raises(IntegrityError, match="int16"):
        spectro.decode_wav(tmp_path / "f.wav")
    write_wav(tmp_path / "s.wav", np.zeros((10, 2), dtype=np.int16))
    with pytest.raises(IntegrityError, match="mono"):
        spectro.decode_wav(tmp_path / "s.wav")


def test_compute_logmels_pool_equals_serial_and_never_uses_torchaudio_load(tmp_path, monkeypatch):
    import torchaudio

    monkeypatch.setattr(torchaudio, "load", lambda *a, **k: pytest.fail("torchaudio.load used"))
    rng = np.random.default_rng(3)
    paths = []
    for i, n in enumerate([12000, 16000, 17001, 9000, 16000]):
        p = tmp_path / f"c{i}.wav"
        write_wav(p, rng.integers(-3000, 3000, size=n).astype(np.int16))
        paths.append(p)
    x1, n1 = spectro.compute_logmels(paths, 16000, workers=1)
    x2, n2 = spectro.compute_logmels(paths, 16000, workers=2)
    assert x1.shape == (5, 32, 32) and x1.dtype == np.float32
    assert n1.tolist() == [12000, 16000, 17001, 9000, 16000] == n2.tolist()
    assert np.array_equal(x1, x2)
    # the same clip alone gives the same bytes
    x3, _ = spectro.compute_logmels(paths[2:3], 16000, workers=1)
    assert np.array_equal(x1[2], x3[0])


def test_compute_logmels_rejects_a_clip_with_the_wrong_sample_rate(tmp_path):
    write_wav(tmp_path / "a.wav", np.zeros(100, dtype=np.int16), 8000)
    with pytest.raises(IntegrityError, match="8000"):
        spectro.compute_logmels([tmp_path / "a.wav"], 16000, workers=1)


def test_resample_48k_matches_torchaudio_and_length(tmp_path):
    import torch
    import torchaudio

    rng = np.random.default_rng(4)
    pcm = rng.integers(-2000, 2000, size=30000).astype(np.int16)
    write_wav(tmp_path / "a.wav", pcm, 48000)
    x, n = spectro.compute_logmels([tmp_path / "a.wav"], 48000, workers=1)
    assert n.tolist() == [10000]  # 30000 samples at 48 kHz = 10000 at 16 kHz
    w = torch.from_numpy(pcm.astype(np.float32) / 32768.0)[None]
    w16 = torchaudio.transforms.Resample(48000, 16000)(w).numpy()[0]
    assert w16.shape == (10000,)
    expected = logmel(fix_length(w16)[None])[0]
    assert np.array_equal(x[0], expected)


# ------------------------------------------------------------------ splits and maps


def test_speaker_split_disjoint_counts():
    ids = [f"{i:02d}" for i in range(1, 61)]
    split = audiomnist.speaker_split(ids[::-1])  # input order must not matter
    assert {k: len(v) for k, v in split.items()} == {"train": 40, "val": 8, "test": 12}
    sets = [set(v) for v in split.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set().union(*sets) == set(ids)
    perm = np.random.default_rng(0).permutation(60)
    shuffled = [ids[i] for i in perm]
    assert split["test"] == sorted(shuffled[:12])
    assert split["val"] == sorted(shuffled[12:20])
    assert split["train"] == sorted(shuffled[20:])


def test_speaker_split_rejects_a_wrong_speaker_count():
    with pytest.raises(IntegrityError, match="60"):
        audiomnist.speaker_split([f"{i:02d}" for i in range(59)])


def test_subsample_stratified_counts():
    y = np.repeat([0, 1, 2], [40, 30, 15])  # n = 85
    for frac, want in ((0.5, 43), (0.25, 21)):  # rhu(42.5) = 43 (sklearn ceil would also say 43)
        idx = speech.subsample_train(y, frac)
        assert len(idx) == want and (np.diff(idx) > 0).all()
        counts = np.bincount(y[idx], minlength=3)
        for c, n_c in zip(counts, (40, 30, 15), strict=True):
            assert np.floor(n_c * frac) <= c <= np.ceil(n_c * frac)
    assert np.array_equal(speech.subsample_train(y, 0.5), speech.subsample_train(y, 0.5))
    # the 0.25 ties: rhu(0.25 * 86) = rhu(21.5) = 22, where Python's round() gives 22 and
    # banker's rounding of 2.5-style ties would not; 0.5 * 85 = 42.5 -> 43 where round() = 42
    assert len(speech.subsample_train(np.repeat([0, 1], [43, 42]), 0.5)) == 43
    assert len(speech.subsample_train(np.repeat([0, 1], [43, 43]), 0.25)) == 22


def test_sc_lists_define_split():
    clips = ["a/1.wav", "a/2.wav", "a/3.wav", "b/1.wav", "b/2.wav", "b/3.wav"]
    idx = speech.sc_split(clips, ["a/2.wav", "b/3.wav"], ["b/1.wav"])
    assert idx["val"].tolist() == [1, 5]
    assert idx["test"].tolist() == [3]
    assert idx["train"].tolist() == [0, 2, 4]
    with pytest.raises(IntegrityError, match="not in the archive"):
        speech.sc_split(clips, ["zzz/1.wav"], [])
    with pytest.raises(IntegrityError, match="both"):
        speech.sc_split(clips, ["a/1.wav"], ["a/1.wav"])


def test_sc11_label_map_is_keywords_then_unknown():
    assert speech.KEYWORDS == tuple(sorted(speech.KEYWORDS))
    assert speech.KEYWORDS == (
        "down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes",
    )  # fmt: skip
    words = [*speech.KEYWORDS, "bed", "cat", "zero"]
    lmap = speech.sc11_label_map(words)
    assert [lmap[k] for k in speech.KEYWORDS] == list(range(10))
    assert lmap["bed"] == lmap["cat"] == lmap["zero"] == 10
    with pytest.raises(IntegrityError, match="keyword"):
        speech.sc11_label_map(["yes", "bed"])


def test_label_map_from_train_and_subset_hardening():
    assert speech.sc35_label_map(["yes", "bed", "yes", "cat"], ["cat"], ["bed"]) == {
        "bed": 0, "cat": 1, "yes": 2,
    }  # fmt: skip
    with pytest.raises(IntegrityError, match="test"):
        speech.sc35_label_map(["yes"], ["yes"], ["no"])
    with pytest.raises(IntegrityError, match="val"):
        speech.sc35_label_map(["yes"], ["no"], ["yes"])


# ------------------------------------------------------------------ fake SpeechCommands


FAKE_WORDS = (*speech.KEYWORDS, "bed", "cat", "dog")
CLIPS_PER_WORD = 12
FAKE_SC_COUNTS = {
    "clips": 156, "train": 104, "val": 26, "test": 26,
    "words": 13, "classes": 13, "sample_rate": 16000, "length": 16000,
    "split_clips": {"train": 104, "val": 26, "test": 26},
}  # fmt: skip


def make_sc_tree(root: Path, words=FAKE_WORDS, n=CLIPS_PER_WORD, seed=0) -> Path:
    """Fake archive: per word n clips; clip k%6==0 is val, k%6==1 is test, the rest train."""
    rng = np.random.default_rng(seed)
    val, test = [], []
    for w in words:
        for k in range(n):
            length = {0: 12000, 3: 17000}.get(k % 4, 16000)
            name = f"{w}/{(zlib.crc32(w.encode()) % 997) * 1000 + k:08x}_nohash_{k % 3}.wav"
            write_wav(root / name, rng.integers(-8000, 8000, size=length).astype(np.int16))
            (val if k % 6 == 0 else test if k % 6 == 1 else []).append(name)
    write_wav(root / "_background_noise_" / "noise.wav", np.zeros(20, dtype=np.int16))
    (root / "validation_list.txt").write_text("\n".join(sorted(val)) + "\n")
    (root / "testing_list.txt").write_text("\n".join(sorted(test)) + "\n")
    (root / "README.md").write_text("fake\n")
    return root


@pytest.fixture
def sc_raw(tmp_path):
    return make_sc_tree(tmp_path / "raw_sc")


def spec_for(view="sc35", frac=1.0, counts=None):
    counts = dict(counts or FAKE_SC_COUNTS)
    if view == "sc11":
        counts["classes"] = 11
    return SpeechSpec(slug=f"fake{view}", view=view, train_frac=frac, published_counts=counts)


def _hash_tree(root: Path) -> dict:
    return registry._hash_tree(root)


def test_list_clips_is_sorted_and_skips_background_noise(sc_raw):
    clips = speech.list_clips(sc_raw)
    assert len(clips) == 156 and clips == sorted(clips)
    assert not any(c.startswith("_background_noise_") for c in clips)
    assert all(c.endswith(".wav") for c in clips)


def test_prepare_sc_output_contract(sc_raw, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    prepare_sc(sc_raw, out, spec_for(), workers=1)
    obs = json.loads((out / "observed_counts.json").read_text())
    assert obs == FAKE_SC_COUNTS
    z = {s: np.load(out / f"{s}.npz") for s in ("train", "val", "test")}
    assert [z[s]["x"].shape for s in z] == [(104, 32, 32), (26, 32, 32), (26, 32, 32)]
    assert all(z[s]["x"].dtype == np.float16 and z[s]["y"].dtype == np.int64 for s in z)
    extra = json.loads((out / "manifest_extra.json").read_text())
    words = sorted(FAKE_WORDS)
    assert extra["label_map"] == {w: i for i, w in enumerate(words)}
    # train statistics only: per-mel mean ~0 / std ~1 on train, and not on val/test
    xtr = z["train"]["x"].astype(np.float64)
    assert np.abs(xtr.mean(axis=(0, 2))).max() < 5e-3
    assert np.allclose(xtr.std(axis=(0, 2)), 1.0, atol=5e-3)
    stats = json.loads((out / "norm_stats.json").read_text())
    assert stats["ddof"] == 0 and stats["epsilon"] == 1e-8 and len(stats["mean"]) == 32
    # clips shorter / longer than 1 s are counted
    assert extra["n_zero_padded"] == 156 // 4 and extra["n_cropped"] == 156 // 4


def test_prepare_sc_split_follows_the_official_lists(sc_raw, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    prepare_sc(sc_raw, out, spec_for(), workers=1)
    clips = speech.list_clips(sc_raw)
    val = set((sc_raw / "validation_list.txt").read_text().split())
    test = set((sc_raw / "testing_list.txt").read_text().split())
    idx = {s: registry.read_index_file(out / "splits" / f"{s}.json") for s in registry.SPLITS}
    assert {clips[i] for i in idx["val"]} == val
    assert {clips[i] for i in idx["test"]} == test
    assert {clips[i] for i in idx["train"]} == set(clips) - val - test
    lmap = json.loads((out / "manifest_extra.json").read_text())["label_map"]
    y = np.load(out / "train.npz")["y"]
    assert [lmap[clips[i].split("/")[0]] for i in idx["train"]] == y.tolist()


def test_prepare_sc_normalisation_ignores_val_and_test(sc_raw, tmp_path):
    """Changing only a val clip leaves the train array and the stats byte-identical."""
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    for o in (out1, out2):
        o.mkdir()
    prepare_sc(sc_raw, out1, spec_for(), workers=1)
    val_clip = (sc_raw / "validation_list.txt").read_text().split()[0]
    write_wav(sc_raw / val_clip, np.full(16000, 20000, dtype=np.int16))
    prepare_sc(sc_raw, out2, spec_for(), workers=1)
    for name in ("train.npz", "norm_stats.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    assert (out1 / "val.npz").read_bytes() != (out2 / "val.npz").read_bytes()


def test_prepare_sc_is_deterministic_byte_for_byte(sc_raw, tmp_path):
    outs = []
    for name in ("a", "b"):
        o = tmp_path / name
        o.mkdir()
        prepare_sc(sc_raw, o, spec_for(), workers=2 if name == "a" else 1)
        outs.append(_hash_tree(o))
    assert outs[0] == outs[1]


def test_sc35b_and_sc35c_subsample_only_train(sc_raw, tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    prepare_sc(sc_raw, full, spec_for(), workers=1)
    for frac, want_train in ((0.5, 52), (0.25, 26)):
        out = tmp_path / f"b{frac}"
        out.mkdir()
        counts = {**FAKE_SC_COUNTS, "split_clips": {"train": want_train, "val": 26, "test": 26}}
        prepare_sc(sc_raw, out, spec_for("sc35", frac, counts), workers=1)
        sizes = {s: len(registry.read_index_file(out / "splits" / f"{s}.json")) for s in
                 registry.SPLITS}  # fmt: skip
        assert sizes == {"train": want_train, "val": 26, "test": 26}
        obs = json.loads((out / "observed_counts.json").read_text())
        assert obs["train"] == 104 and obs["val"] == 26 and obs["test"] == 26  # raw lists
        # every class stays in train; label map identical to the full view
        ytr = np.load(out / "train.npz")["y"]
        assert set(ytr.tolist()) == set(range(13))
        a = json.loads((out / "manifest_extra.json").read_text())["label_map"]
        b = json.loads((full / "manifest_extra.json").read_text())["label_map"]
        assert a == b


def test_sc35b_index_space_is_its_own_rows(sc_raw, tmp_path):
    out = tmp_path / "b"
    out.mkdir()
    counts = {**FAKE_SC_COUNTS, "split_clips": {"train": 52, "val": 26, "test": 26}}
    prepare_sc(sc_raw, out, spec_for("sc35", 0.5, counts), workers=1)
    idx = {s: registry.read_index_file(out / "splits" / f"{s}.json") for s in registry.SPLITS}
    total = sum(len(v) for v in idx.values())
    assert total == 52 + 26 + 26
    assert np.array_equal(np.sort(np.concatenate(list(idx.values()))), np.arange(total))


def test_sc35b_logmel_rows_equal_sc35_rows_bitwise(sc_raw, tmp_path):
    """Un-normalise via the stored stats is lossy in float16, so compare the raw log-mels."""
    paths = sorted(p for p in sc_raw.glob("*/*.wav") if not p.parent.name.startswith("_"))
    full, _ = spectro.compute_logmels(paths, 16000, workers=1)
    some, _ = spectro.compute_logmels(paths[10:20], 16000, workers=1)
    assert np.array_equal(full[10:20], some)


def test_sc11_merges_labels_only(sc_raw, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for o in (a, b):
        o.mkdir()
    prepare_sc(sc_raw, a, spec_for(), workers=1)
    prepare_sc(sc_raw, b, spec_for("sc11"), workers=1)
    for name in ("train.npz", "val.npz", "test.npz"):
        xa, xb = np.load(a / name)["x"], np.load(b / name)["x"]
        assert np.array_equal(xa, xb)  # same clips, same tokenizer input
    for name in ("norm_stats.json", "medprobe.json", "mu_subsample.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    for s in registry.SPLITS:
        assert (a / "splits" / f"{s}.json").read_bytes() == (
            b / "splits" / f"{s}.json"
        ).read_bytes()
    extra = json.loads((b / "manifest_extra.json").read_text())
    assert extra["label_map"] == {
        **{k: i for i, k in enumerate(speech.KEYWORDS)}, "bed": 10, "cat": 10, "dog": 10,
    }  # fmt: skip
    y = np.load(b / "train.npz")["y"]
    assert set(y.tolist()) == set(range(11))


def test_prepare_sc_counts_are_asserted(sc_raw, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for key, bad in (("train", 105), ("clips", 157), ("words", 14), ("test", 25)):
        spec = spec_for(counts={**FAKE_SC_COUNTS, key: bad})
        with pytest.raises(IntegrityError, match=key):
            prepare_sc(sc_raw, out, spec, workers=1)
    assert list(out.iterdir()) == []  # nothing written before the assertion


def test_post_subsample_counts_are_asserted_before_anything_is_decoded(
    sc_raw, tmp_path, monkeypatch
):
    """03 §1b.3: sc35b train must be exactly rhu(0.5 * n); a different size aborts pre-write."""
    monkeypatch.setattr(
        spectro, "compute_logmels", lambda *a, **k: pytest.fail("decoded before the count check")
    )
    out = tmp_path / "out"
    out.mkdir()
    bad = {**FAKE_SC_COUNTS, "split_clips": {"train": 53, "val": 26, "test": 26}}
    with pytest.raises(IntegrityError, match="split_clips"):
        prepare_sc(sc_raw, out, spec_for("sc35", 0.5, bad), workers=1)
    assert list(out.iterdir()) == []
    # the unsubsampled view must keep every train clip
    short = {**FAKE_SC_COUNTS, "split_clips": {"train": 52, "val": 26, "test": 26}}
    with pytest.raises(IntegrityError, match="split_clips"):
        prepare_sc(sc_raw, out, spec_for("sc35", 1.0, short), workers=1)
    assert list(out.iterdir()) == []


def test_observed_counts_record_the_post_subsample_sizes(sc_raw, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    counts = {**FAKE_SC_COUNTS, "split_clips": {"train": 26, "val": 26, "test": 26}}
    prepare_sc(sc_raw, out, spec_for("sc35", 0.25, counts), workers=1)
    obs = json.loads((out / "observed_counts.json").read_text())
    assert obs["split_clips"] == {"train": 26, "val": 26, "test": 26}
    assert obs == counts  # what verify compares with published_counts


def test_prepare_sc_aborts_when_a_test_word_is_absent_from_train(sc_raw, tmp_path):
    """A word whose clips are all val/test cannot get a train label (Task 7 hardening)."""
    dog = {p.relative_to(sc_raw).as_posix() for p in (sc_raw / "dog").glob("*.wav")}
    val = {*(sc_raw / "validation_list.txt").read_text().split()} - dog
    test = {*(sc_raw / "testing_list.txt").read_text().split()} | dog
    (sc_raw / "validation_list.txt").write_text("\n".join(sorted(val)) + "\n")
    (sc_raw / "testing_list.txt").write_text("\n".join(sorted(test)) + "\n")
    counts = {**FAKE_SC_COUNTS, "train": 156 - len(val) - len(test), "val": len(val),
              "test": len(test)}  # fmt: skip
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(IntegrityError, match="test.*dog|dog"):
        prepare_sc(sc_raw, out, spec_for(counts=counts), workers=1)
    assert list(out.iterdir()) == []


def test_prepare_sc_rejects_a_non_16k_clip(sc_raw, tmp_path):
    clip = next(iter(sorted((sc_raw / "yes").glob("*.wav"))))
    write_wav(clip, np.zeros(8000, dtype=np.int16), 8000)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(IntegrityError, match="8000"):
        prepare_sc(sc_raw, out, spec_for(), workers=1)


# ------------------------------------------------------------------ SC fetch


def make_tar(path: Path, members: list[tuple[str, bytes | tuple]]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, content in members:
            info = tarfile.TarInfo(name)
            if isinstance(content, tuple):
                kind, target = content
                info.type = tarfile.SYMTYPE if kind == "sym" else tarfile.LNKTYPE
                info.linkname = target
                tf.addfile(info)
            else:
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "member",
    [
        ("../evil.txt", b"x"),
        ("a/../../evil.txt", b"x"),
        ("/abs_evil.txt", b"x"),
        ("link", ("sym", "/etc/passwd")),
        ("link", ("sym", "../outside")),
        ("hard", ("hard", "../../etc/passwd")),
    ],
    ids=["dotdot", "nested-dotdot", "absolute", "symlink-abs", "symlink-rel", "hardlink"],
)
def test_safe_extract_rejects_escaping_members(tmp_path, member):
    tar = tmp_path / "bad.tar.gz"
    make_tar(tar, [("ok.txt", b"fine"), member])
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(IntegrityError, match="unsafe"):
        speech.safe_extract(tar, dest)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "abs_evil.txt").exists()
    assert not (dest.parent / "evil.txt").exists()


def test_safe_extract_extracts_a_good_archive(tmp_path):
    tar = tmp_path / "good.tar.gz"
    make_tar(tar, [("./yes/a.wav", b"123"), ("./validation_list.txt", b"yes/a.wav\n")])
    dest = tmp_path / "dest"
    dest.mkdir()
    speech.safe_extract(tar, dest)
    assert (dest / "yes" / "a.wav").read_bytes() == b"123"
    assert (dest / "validation_list.txt").is_file()


def test_safe_extract_rejects_oversized_archives(tmp_path):
    tar = tmp_path / "big.tar.gz"
    make_tar(tar, [("a.bin", b"x" * 100)])
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(IntegrityError, match="unsafe"):
        speech.safe_extract(tar, dest, max_bytes=50)


def test_fetch_sc_downloads_into_the_cache_verifies_and_extracts(tmp_path):
    tar = tmp_path / "src" / "sc.tar.gz"
    tar.parent.mkdir()
    make_tar(tar, [("./yes/a.wav", b"123"), ("./testing_list.txt", b"")])
    raw_parent = tmp_path / "data" / "raw" / "speechcommands"
    partial = raw_parent / ".fake.partial"
    partial.mkdir(parents=True)
    speech.fetch_sc(partial, url=tar.as_uri(), sha256=sha(tar))
    assert (partial / "yes" / "a.wav").read_bytes() == b"123"
    # the verified tarball stays in <data_root>/downloads, outside every raw dir
    cached = tmp_path / "data" / "downloads" / "sc.tar.gz"
    assert cached.read_bytes() == tar.read_bytes()
    assert not (tmp_path / "data" / "downloads" / "sc.tar.gz.part").exists()
    assert [p.name for p in raw_parent.iterdir()] == [".fake.partial"]
    assert not any(p.name == "sc.tar.gz" for p in partial.rglob("*"))


def test_fetch_sc_second_slug_reuses_the_cached_tarball_without_the_network(tmp_path):
    tar = tmp_path / "src" / "sc.tar.gz"
    tar.parent.mkdir()
    make_tar(tar, [("yes/a.wav", b"123"), ("validation_list.txt", b""), ("testing_list.txt", b"")])
    p1 = tmp_path / "data" / "raw" / "speechcommands" / ".a.partial"
    p1.mkdir(parents=True)
    digest = sha(tar)
    speech.fetch_sc(p1, url=tar.as_uri(), sha256=digest)
    tar.unlink()  # the source is gone; only the cache remains
    p2 = tmp_path / "data" / "raw" / "speechcommands" / ".b.partial"
    p2.mkdir()
    speech.fetch_sc(p2, url=tar.as_uri(), sha256=digest)
    assert (p2 / "yes" / "a.wav").read_bytes() == b"123"


def test_fetch_sc_rejects_a_tarball_with_the_wrong_sha256(tmp_path):
    tar = tmp_path / "src" / "sc.tar.gz"
    tar.parent.mkdir()
    make_tar(tar, [("yes/a.wav", b"123")])
    partial = tmp_path / "data" / "raw" / "speechcommands" / ".fake.partial"
    partial.mkdir(parents=True)
    with pytest.raises(IntegrityError, match="sha256"):
        speech.fetch_sc(partial, url=tar.as_uri(), sha256="0" * 64)
    assert list(partial.iterdir()) == []
    assert [p.name for p in partial.parent.iterdir()] == [".fake.partial"]
    assert list((tmp_path / "data" / "downloads").iterdir()) == []  # no corrupt cache left


def test_fetch_sc_reuses_a_sibling_raw_dir_instead_of_downloading(tmp_path):
    parent = tmp_path / "data" / "raw" / "speechcommands"
    sibling = parent / "sc35"
    make_sc_tree(sibling, words=("yes", "no"), n=2)
    partial = parent / ".sc35b.partial"
    partial.mkdir()
    speech.fetch_sc(partial, url=(tmp_path / "does-not-exist").as_uri(), sha256="0" * 64)
    assert _hash_tree(partial) == _hash_tree(sibling)
    # hard links: no second copy of the audio on disk
    a, b = sibling / "yes" / next((sibling / "yes").iterdir()).name, None
    b = partial / a.relative_to(sibling)
    assert a.stat().st_ino == b.stat().st_ino


# ------------------------------------------------------------------ fake AudioMNIST


AM_COUNTS = {
    "clips": 1200, "speakers": 60, "clips_per_speaker": 20, "sample_rate": 48000,
    "length": 16000, "classes": 10, "split_clips": {"train": 800, "val": 160, "test": 240},
}  # fmt: skip


def make_am_tree(root: Path, seed=0, reps=2) -> Path:
    rng = np.random.default_rng(seed)
    for s in range(1, 61):
        spk = f"{s:02d}"
        for d in range(10):
            for r in range(reps):
                n = 50000 if (s, d, r) == (3, 4, 1) else int(rng.integers(3000, 40000))
                pcm = rng.integers(-5000, 5000, size=n).astype(np.int16)
                write_wav(root / "data" / spk / f"{d}_{spk}_{r}.wav", pcm, 48000)
    (root / "LICENSE").write_text("MIT License (fake)\n")
    (root / "SOURCE_COMMIT").write_text("0" * 40 + "\n")
    (root / "audioMNIST_meta.txt").write_text("{}\n")
    return root


@pytest.fixture(scope="module")
def am_raw(tmp_path_factory):
    return make_am_tree(tmp_path_factory.mktemp("am") / "raw")


def test_prepare_audiomnist_contract(am_raw, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    audiomnist.prepare_audiomnist(am_raw, out, AM_COUNTS, workers=1)
    assert json.loads((out / "observed_counts.json").read_text()) == AM_COUNTS
    sizes = {s: np.load(out / f"{s}.npz")["x"].shape for s in registry.SPLITS}
    assert sizes == {"train": (800, 32, 32), "val": (160, 32, 32), "test": (240, 32, 32)}
    extra = json.loads((out / "manifest_extra.json").read_text())
    assert extra["label_map"] == {str(d): d for d in range(10)}
    assert extra["source_commit"] == "0" * 40
    assert extra["license_file"] == "LICENSE"
    assert extra["license_sha256"] == hashlib.sha256(b"MIT License (fake)\n").hexdigest()
    spk = extra["speakers"]
    assert [len(spk[s]) for s in registry.SPLITS] == [40, 8, 12]
    assert not (set(spk["train"]) & set(spk["val"]) | set(spk["train"]) & set(spk["test"])
                | set(spk["val"]) & set(spk["test"]))  # fmt: skip
    # clips are addressed by sorted path; the split indices select exactly those speakers
    paths = sorted(p.relative_to(am_raw).as_posix() for p in am_raw.glob("data/*/*.wav"))
    for s in registry.SPLITS:
        idx = registry.read_index_file(out / "splits" / f"{s}.json")
        assert {paths[i].split("/")[1] for i in idx} == set(spk[s])
        y = np.load(out / f"{s}.npz")["y"]
        assert [int(Path(paths[i]).name.split("_")[0]) for i in idx] == y.tolist()
    assert extra["n_cropped"] >= 1 and extra["n_zero_padded"] > 0


def test_prepare_audiomnist_is_deterministic_and_pools_agree(am_raw, tmp_path):
    hashes = []
    for name, w in (("a", 1), ("b", 2)):
        o = tmp_path / name
        o.mkdir()
        audiomnist.prepare_audiomnist(am_raw, o, AM_COUNTS, workers=w)
        hashes.append(_hash_tree(o))
    assert hashes[0] == hashes[1]


def test_prepare_audiomnist_asserts_counts_and_speaker_folder_matches_filename(am_raw, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(IntegrityError, match="clips"):
        audiomnist.prepare_audiomnist(am_raw, out, {**AM_COUNTS, "clips": 1199}, workers=1)
    bad = tmp_path / "bad"
    shutil.copytree(am_raw, bad)
    shutil.move(bad / "data" / "01" / "0_01_0.wav", bad / "data" / "02" / "0_01_0.wav")
    with pytest.raises(IntegrityError, match="speaker"):
        audiomnist.prepare_audiomnist(bad, out, AM_COUNTS, workers=1)


def test_audiomnist_split_clip_counts_are_asserted_before_decoding(am_raw, tmp_path, monkeypatch):
    monkeypatch.setattr(
        spectro, "compute_logmels", lambda *a, **k: pytest.fail("decoded before the count check")
    )
    out = tmp_path / "o"
    out.mkdir()
    bad = {**AM_COUNTS, "split_clips": {"train": 801, "val": 160, "test": 239}}
    with pytest.raises(IntegrityError, match="split_clips"):
        audiomnist.prepare_audiomnist(am_raw, out, bad, workers=1)
    assert list(out.iterdir()) == []


def test_prepare_audiomnist_requires_a_license_file(am_raw, tmp_path):
    bad = tmp_path / "nolic"
    shutil.copytree(am_raw, bad)
    (bad / "LICENSE").unlink()
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(IntegrityError, match="LICENSE"):
        audiomnist.prepare_audiomnist(bad, out, AM_COUNTS, workers=1)


# ------------------------------------------------------------------ AudioMNIST fetch (git)


def _git(cwd: Path, *args: str) -> str:
    env = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(cwd), "PATH": "/usr/bin:/bin:/usr/local/bin",
    }  # fmt: skip
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args], cwd=cwd, env=env, check=True,
        capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip


@pytest.fixture
def am_repo(tmp_path):
    repo = tmp_path / "upstream"
    (repo / "data" / "01").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "master")
    (repo / "LICENSE").write_text("MIT v1\n")
    (repo / "data" / "01" / "0_01_0.wav").write_bytes(b"RIFFv1")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "LICENSE").write_text("MIT v2\n")
    _git(repo, "commit", "-q", "-am", "two")
    return repo, first, _git(repo, "rev-parse", "HEAD")


def test_fetch_audiomnist_pins_head_and_drops_dot_git(am_repo, tmp_path):
    repo, _, head = am_repo
    partial = tmp_path / "data" / "raw" / ".audiomnist.partial"
    partial.mkdir(parents=True)
    audiomnist.fetch_audiomnist(partial, repo_url=str(repo))
    assert (partial / "SOURCE_COMMIT").read_text() == head + "\n"
    assert (partial / "LICENSE").read_text() == "MIT v2\n"
    assert not (partial / ".git").exists()
    assert (partial / "data" / "01" / "0_01_0.wav").read_bytes() == b"RIFFv1"


def test_fetch_audiomnist_reuses_the_commit_recorded_in_the_manifest(am_repo, tmp_path):
    repo, first, head = am_repo
    assert first != head
    data_root = tmp_path / "data"
    (data_root / "manifests").mkdir(parents=True)
    (data_root / "manifests" / "audiomnist.json").write_text(
        canonical_json({"source_commit": first})
    )
    partial = data_root / "raw" / ".audiomnist.partial"
    partial.mkdir(parents=True)
    audiomnist.fetch_audiomnist(partial, repo_url=str(repo))
    assert (partial / "SOURCE_COMMIT").read_text() == first + "\n"
    assert (partial / "LICENSE").read_text() == "MIT v1\n"


def test_fetch_audiomnist_rejects_symlinks_in_the_repo(tmp_path):
    repo = tmp_path / "up"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "master")
    (repo / "LICENSE").write_text("x\n")
    (repo / "evil").symlink_to("/etc/passwd")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    partial = tmp_path / "data" / "raw" / ".audiomnist.partial"
    partial.mkdir(parents=True)
    with pytest.raises(IntegrityError, match="symlink"):
        audiomnist.fetch_audiomnist(partial, repo_url=str(repo))


# ------------------------------------------------------------------ through the registry

_STATE: dict = {}


def _copy_fetch(raw_dir: Path) -> None:
    shutil.copytree(_STATE["src"], raw_dir, dirs_exist_ok=True)


def _prep_sc35(raw_dir: Path, out_dir: Path) -> None:
    prepare_sc(raw_dir, out_dir, spec_for(), workers=1)


def _prep_sc11(raw_dir: Path, out_dir: Path) -> None:
    prepare_sc(raw_dir, out_dir, spec_for("sc11"), workers=1)


def _prep_am(raw_dir: Path, out_dir: Path) -> None:
    audiomnist.prepare_audiomnist(raw_dir, out_dir, AM_COUNTS, workers=1)


def _entry(slug, prep, counts, sub, domain="audio") -> DatasetEntry:
    return DatasetEntry(
        slug=slug, domain=domain, role="fixture", fetch=_copy_fetch, prep=prep,
        published_counts=counts, prep_config={"fixture": slug},
        meta={"name": slug, "source_url": "file://fixture", "license_note": "none",
              "loader": "scipy", "slot": "AU-X"},
        raw_subdir=sub,
    )  # fmt: skip


def test_sc35_through_the_registry(sc_raw, data_root):
    _STATE["src"] = sc_raw
    entry = registry.register(
        _entry("tinysc35", _prep_sc35, FAKE_SC_COUNTS, "speechcommands/tinysc35")
    )
    build_processed("tinysc35", data_root)
    verify("tinysc35", data_root)
    rebuild_check("tinysc35", data_root)
    m = read_manifest("tinysc35", data_root)
    assert m["split_counts"] == {"train": 104, "val": 26, "test": 26}
    assert len(m["label_map"]) == 13
    assert "validation_list.txt" in m["raw_sha256"] and "testing_list.txt" in m["raw_sha256"]
    x, y = load_split("tinysc35", "train", data_root)
    assert x.dtype == np.float16 and x.shape == (104, 32, 32) and y.dtype == np.int64
    assert not (registry.raw_dir(entry, data_root) / "README.md").stat().st_mode & 0o222


def test_sc11_through_the_registry_has_eleven_classes(sc_raw, data_root):
    _STATE["src"] = sc_raw
    counts = {**FAKE_SC_COUNTS, "classes": 11}
    registry.register(_entry("tinysc11", _prep_sc11, counts, "speechcommands/tinysc11"))
    build_processed("tinysc11", data_root)
    verify("tinysc11", data_root)
    m = read_manifest("tinysc11", data_root)
    assert sorted(map(int, m["class_histogram"]["train"])) == list(range(11))


def test_audiomnist_through_the_registry(am_raw, data_root):
    _STATE["src"] = am_raw
    registry.register(_entry("tinyam", _prep_am, AM_COUNTS, "tinyam"))
    build_processed("tinyam", data_root)
    verify("tinyam", data_root)
    rebuild_check("tinyam", data_root)
    m = read_manifest("tinyam", data_root)
    assert m["split_counts"] == {"train": 800, "val": 160, "test": 240}
    assert m["source_commit"] == "0" * 40 and len(m["speakers"]["train"]) == 40


# ------------------------------------------------------------------ the real pool rows


POOL = {
    "sc35": (1.0, "sc35", 35),
    "sc35b": (0.5, "sc35", 35),
    "sc35c": (0.25, "sc35", 35),
    "sc11": (1.0, "sc11", 11),
}


def test_pool_rows_are_registered_with_the_published_counts():
    entries = {e.slug: e for e in (*speech.ENTRIES, *audiomnist.ENTRIES)}
    assert set(entries) == {*POOL, "audiomnist"}
    for slug, (frac, view, classes) in POOL.items():
        kept = {"sc35": 84843, "sc35b": 42422, "sc35c": 21211, "sc11": 84843}[slug]
        e = entries[slug]
        assert e.domain == "audio" and e.raw_subdir == f"speechcommands/{slug}"
        assert e.published_counts == {
            "clips": 105829, "train": 84843, "val": 9981, "test": 11005,
            "words": 35, "classes": classes, "sample_rate": 16000, "length": 16000,
            # 03 §1b.3 "Our train / val / test": sc35b rhu(42,421.5), sc35c rhu(21,210.75)
            "split_clips": {"train": kept, "val": 9981, "test": 11005},
        }  # fmt: skip
        assert e.role == ("primary" if slug == "sc35" else "alternate")
        spec = speech.POOL[slug]
        assert (spec.train_frac, spec.view) == (frac, view)
    am = entries["audiomnist"]
    assert am.role == "primary" and am.raw_subdir == "audiomnist"
    assert am.published_counts == {
        "clips": 30000, "speakers": 60, "clips_per_speaker": 500, "sample_rate": 48000,
        "length": 16000, "classes": 10,
        "split_clips": {"train": 20000, "val": 4000, "test": 6000},  # 03 §2.2: 40 / 8 / 12 spk
    }  # fmt: skip


def test_published_split_sizes_follow_round_half_up():
    from jepa_mu.utils.numeric import round_half_up

    assert round_half_up(0.5 * 84843) == 42422 and round_half_up(0.25 * 84843) == 21211


def test_modules_are_wired_into_the_cli_and_helper_hash():
    assert {"jepa_mu.data.speech", "jepa_mu.data.audiomnist"} <= set(registry.ENTRY_MODULES)
    assert "jepa_mu.data.spectro" in registry.HELPER_MODULES
    assert registry.HELPER_MODULES == tuple(sorted(registry.HELPER_MODULES))
    entries = [*speech.ENTRIES, *audiomnist.ENTRIES]
    pvs = {registry.prep_version(e) for e in entries}
    assert len(pvs) == len(entries)


def test_editing_spectro_reversions_the_audio_rows(monkeypatch):
    entry = speech.ENTRIES[0]
    original = registry._module_source
    pv = registry.prep_version(entry)
    monkeypatch.setattr(
        registry,
        "_module_source",
        lambda n: original(n) + ("#x" if n == spectro.__name__ else ""),
    )
    assert registry.prep_version(entry) != pv


def test_importing_the_audio_modules_does_not_import_torch():
    code = (
        "import sys\n"
        "from jepa_mu.data import speech, audiomnist, spectro, registry\n"
        "[__import__(m) for m in registry.HELPER_MODULES]\n"
        "print('torch' in sys.modules, 'torchaudio' in sys.modules)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], check=False, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["False", "False"]
