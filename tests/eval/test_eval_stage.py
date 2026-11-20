"""``eval.stage``: the GPU stage, the CPU stage, Arm R's primary and P7's re-evaluation (plan
Task 27).

Spec: digest A G-A1, G-A5, G-A8 (RD-A8), G-A12, G-A14, G-A15, G-A17, T16, T17; digest C G-12;
rulings X1, X2, X9; plan R5, R6, R21; the controller's parked rulings for Task 27.

Everything runs on the CPU (``device="cpu"``, ``CUDA_VISIBLE_DEVICES=""``): the GPU stage's logic
does not depend on the device, only its bytes do. Two kinds of run directory are used:

* **built**: real weights of the tiny recipe (d_fam 16, one block) over a fake processed FordA
  (300/40/20 rows), extracted by the real ``gpu_stage``: the stage end to end;
* **crafted**: a cache written directly with ``write_cache`` (and the audit files), so a CPU-stage
  test can place one NaN row or a chosen count exactly where it wants it.
"""

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fixtures.grid_root import grid_config, make_root

from jepa_mu.analysis import results_io as rio
from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.data.tokenizers import TOKENIZER_SPECS
from jepa_mu.eval import stage
from jepa_mu.eval.attentive import AttentiveProbe
from jepa_mu.eval.cache import SPLITS, cache_dir, read_meta, write_cache
from jepa_mu.eval.cache_gc import cached_arrays
from jepa_mu.eval.features import encoder_sha256
from jepa_mu.eval.protocol import (
    AUDIT_BATCH,
    AUDIT_MASK_SEEDS,
    CPU_PROBE_THREADS,
    PROBE_EPOCHS,
    PROBE_LRS,
    PROBE_SEEDS,
)
from jepa_mu.models.encoders import build_encoder
from jepa_mu.runner.queue import git_head
from jepa_mu.runner.run import read_status, try_exclusive_lock, write_status
from jepa_mu.runner.sweep import read_frozen_config, read_point_record
from jepa_mu.train.checkpoint import write_weights
from jepa_mu.train.data import (
    ValMasks,
    build_val_masks,
    load_eval_split,
    load_train_data,
    val_masks_digest,
)
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import decode_csv_lines, encode_csv_line, rows_as_dicts
from jepa_mu.utils.seeding import CUBLAS_WORKSPACE_CONFIG
from jepa_mu.utils.store import DuplicateKeyError

REPO = Path(__file__).resolve().parents[2]
SIZES = {"train": 300, "val": 40, "test": 20}  # FordA's fake splits: n_val 40, n_test 20
P0, P1 = "p2-forda-b1-jepa-s0", "p2-forda-b1-jepa-s1"
S0, R0 = "p2-forda-b1-sup-s0", "p2-forda-b1-rand-s0"
P_SWEEP, S_SWEEP = "p2-forda-b1-jepa-s0-lrB", "p2-forda-b1-sup-s0-lrB"
LAUNCH = {
    "config_hash": "0123456789ab",
    "code_commit": "abcdef0",
    "env_fingerprint": "ba9876543210",
}
D, C = 16, 2  # the tiny recipe's d_fam; FordA's classes
CPU = torch.device("cpu")


def _test_module(name: str, rel: str):
    """A sibling test module loaded by path (the test directories are not packages)."""
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DATA = _test_module("_stage_data_fakes", "tests/train/test_train_data.py")
_JEPA = _test_module("_stage_jepa_tests", "tests/train/test_train_jepa.py")
tiny_recipe = _JEPA._tiny_recipe  # the real b1 recipe, narrowed to d_fam 16 and one block


# --------------------------------------------------------------------------- the world


@dataclasses.dataclass
class World:
    root: Path  # the R21 scratch --root: configs/ + results/
    data_root: Path
    runs: Path

    def cfg(self, run_id: str):
        if not (self.root / "configs" / "runs" / f"{run_id}.yaml").exists():
            grid_config(self.root, run_id)
        return read_frozen_config(run_id, root=self.root)


@pytest.fixture
def world(tmp_path, monkeypatch, tf32_off):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(stage, "load_recipe", tiny_recipe)
    data_root = tmp_path / "data"
    _DATA._fake(data_root, "forda", (1, 500), np.float32, C, SIZES)
    runs = tmp_path / "runs"
    runs.mkdir()
    return World(make_root(tmp_path / "root"), data_root, runs)


def _summary(cfg, **over) -> dict:
    """``train_summary.json`` as Task 12/21 write it, for each kind used here (spe 1)."""
    arm, kind, seed = cfg.run.arm, cfg.run.kind, cfg.run.seed
    base = {"run_id": cfg.run.run_id, "kind": kind, "spe": 1, "device": "cpu"}
    if arm == "rand":  # X2: trains nothing
        base |= {"stopped_by": None, "epochs_trained": 0, "gpu_s": 0.0}
    elif kind == "sweep":
        stop = "epoch_cap" if arm == "jepa" else "compute_cap"
        base |= {"stopped_by": stop, "epochs_trained": 13, "gpu_s": 40.0}
    elif arm == "sup":
        base |= {"stopped_by": "plateau", "epochs_trained": 40, "gpu_s": 50.0}
    else:  # an Arm P final: the primary's own fields (Task 12); seed 0 continues to the cap
        cont = seed == 0
        base |= {
            "stopped_by": "epoch_cap" if cont else "plateau",
            "epochs_trained": 300 if cont else 13,
            "gpu_s": 300.0 if cont else 100.0,
            "primary_stopped_by": "plateau",
            "plateau_epoch": 13,
            "primary_gpu_s": 100.0,
        }
        if cfg.horizon.hfix:
            base["hfix_path"] = "hfix.pt"
    if arm != "rand":
        base |= {"peak_vram_bytes": None, "thermal": None}
    return base | over


def _snapshot(step: int, roles: tuple[str, ...], rank: float) -> dict:
    sv = [4.0 - 0.01 * step, 2.0, 1.0, 0.5]
    return {
        "step": step,
        "epoch_frac": float(step),  # spe 1
        "roles": list(roles),
        "sv": sv,
        "sv_c": sv,
        "rankme": rank,
        "rankme_c": rank - 0.5,
        "n_rows": SIZES["train"],
        "probe_set_hash": "f" * 64,
        "encoder": "online",
    }


def _mediators(run_dir: Path, hfix: bool) -> None:
    """``mediators.jsonl``: init and the epoch-0..5 cadence, the primary at e* 13, and (seed 0)
    the ``hfix`` snapshot at the cap (Task 12's role)."""
    snaps = [_snapshot(0, ("init",), 3.0)]
    snaps += [_snapshot(e, ("quarter",), 3.0 + 0.25 * e) for e in range(1, 6)]
    snaps.append(_snapshot(13, ("primary",), 3.75))
    if hfix:
        snaps.append(_snapshot(300, ("hfix",), 3.5))
    text = "".join(json.dumps(s) + "\n" for s in snaps)
    (run_dir / "mediators.jsonl").write_text(text, encoding="utf-8")


def _encoder(seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    return build_encoder(tiny_recipe("b1"), TOKENIZER_SPECS["forda"])


def make_run(w: World, run_id: str, *, summary: dict | None = None, weights: bool = True):
    """A finished run directory: summary, launch ``meta.json``, mediators (Arm P), weights."""
    cfg = w.cfg(run_id)
    run_dir = w.runs / run_id
    run_dir.mkdir()
    summary = _summary(cfg) if summary is None else summary
    (run_dir / "train_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    later = {"code_commit": "fedcba9", "env_fingerprint": "aaaaaaaaaaaa"}  # a resumed start's
    first = {"code_commit": LAUNCH["code_commit"], "env_fingerprint": LAUNCH["env_fingerprint"]}
    meta = {  # the top level is the latest start; the rows must carry the first start's
        "run_id": run_id,
        "config_hash": LAUNCH["config_hash"],
        **later,
        "starts": [s | {"device": "cpu", "preflight": "test"} for s in (first, later)],
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if cfg.run.arm == "jepa" and cfg.run.kind != "sweep":
        _mediators(run_dir, cfg.horizon.hfix)
    if weights and cfg.run.arm != "rand":
        enc = _encoder(100 + cfg.run.seed)
        primary = {"encoder": enc.state_dict()}
        if cfg.run.arm == "sup":
            torch.manual_seed(7)
            primary["head"] = torch.nn.Linear(D, C).state_dict()
        write_weights(run_dir / "primary.pt", primary)
        if cfg.horizon.hfix and summary.get("hfix_path") == "hfix.pt":
            write_weights(run_dir / "hfix.pt", {"encoder": _encoder(200).state_dict()})
    return run_dir, cfg


def craft_cache(
    run_dir: Path,
    ckpt: str = "primary",
    *,
    nan_row: int | None = None,
    split_sha256: str = "s" * 64,
) -> dict:
    """A complete cache for ``ckpt`` of random features (labels: every class in every split)."""
    rng = np.random.default_rng(31)
    arrays = {}
    for s, n in SIZES.items():
        arrays[s] = rng.standard_normal((n, D)).astype(np.float32)
        arrays[f"{s}_y"] = np.asarray(rng.permutation(np.arange(n) % C), dtype=np.int64)
    if nan_row is not None:
        arrays["train"][nan_row, 3] = np.nan
    weights = "primary.pt" if ckpt == "primary" else "hfix.pt"
    meta = {
        "run_id": run_dir.name,
        "weights_file": weights,
        "weights_sha256": sha256_file(run_dir / weights),
        "encoder_sha256": "e" * 64,
        "split_sha256": split_sha256,
        "device": "cpu",
        "eval_commit": "0" * 40,
    }
    write_cache(run_dir, ckpt, arrays, meta)
    return arrays


def craft_audit(run_dir: Path, *, nan_row: int | None = None, n: int = 64) -> None:
    rng = np.random.default_rng(5)
    v = rng.standard_normal((2, n, D))
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    v1, v2 = v.astype(np.float32)
    if nan_row is not None:
        v1[nan_row] = np.nan
    d = cache_dir(run_dir, "primary")
    np.savez(d / "audit.npz", v1=v1, v2=v2)
    (d / "audit.json").write_text(json.dumps({"n": n, "val_masks_digest": ["a", "b"]}))


def _write(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc), encoding="utf-8")


def staged(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / rio.STAGED
    return rows_as_dicts(decode_csv_lines(path.read_bytes()), path)


def majority(y_train, y):
    c = int(np.argmax(np.bincount(y_train)))
    return int(np.count_nonzero(y == c)) / len(y)


def _no_fit(*a, **k):
    raise AssertionError("RD-A8: no probe may be fit on a non-finite checkpoint")


# --------------------------------------------------------------------------- RD-A8


@pytest.mark.parametrize("where", ["features", "views"])
def test_rd_a8_nonfinite_majority(world, monkeypatch, where):
    # RD-A8 (A T16): one NaN row anywhere in the checkpoint's cache, the audit views included
    # (controller ruling), means no probe is fit; every value is the train-majority share.
    run_dir, cfg = make_run(world, P1)
    arrays = craft_cache(run_dir, nan_row=7 if where == "features" else None)
    craft_audit(run_dir, nan_row=3 if where == "views" else None)
    monkeypatch.setattr(stage, "run_protocol", _no_fit)
    monkeypatch.setattr(stage, "knn_correct", _no_fit)

    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0

    meta = read_meta(run_dir, "primary")
    want_nonfinite = (
        {"train": 1, "val": 0, "test": 0} if where == "features" else dict.fromkeys(SPLITS, 0)
    )
    assert meta["nonfinite"] == want_nonfinite  # the counts go in meta.json (write_cache)
    y_tr = arrays["train_y"]
    val_share, test_share = majority(y_tr, arrays["val_y"]), majority(y_tr, arrays["test_y"])
    rows = staged(run_dir)
    assert rows and all(r["note"] == "nonfinite_features" for r in rows)
    assert all(r["status"] == "flagged_degenerate" for r in rows)  # an Arm P primary
    for r in rows:
        if r["endpoint"] == "retrieval":
            assert r["value"] == ""  # RD-A8: retrieval files NaN
        elif r["metric"] == "val_top1_acc":
            assert float(r["value"]) == val_share
        else:
            assert float(r["value"]) == test_share
            if r["endpoint"] == "linear":
                assert r["probe_lr"] == repr(PROBE_LRS[0])  # the 3 LRs tie
    side = json.loads(stage.sidecar_path(run_dir, "primary").read_text())
    assert side["nonfinite"] is True and side["linear"] is None
    assert side["majority_shares"]["val"] == val_share
    if where == "views":
        assert side["audit"] is None  # non-finite views: no audit (controller ruling)
    else:
        assert side["audit"]["n"] == 64  # finite views: the audit still runs (sidecar only)


def test_rd_a8_majority_ties_go_to_the_smallest_class():
    # RD-A8: the train-majority class, ties to the smallest index.
    y_train = np.array([2, 1, 2, 1, 0], dtype=np.int64)  # 1 and 2 tie at 2
    shares = stage.majority_shares(y_train, np.array([1, 1, 2, 0]), np.array([2, 2, 1]))
    assert shares["val"] == 0.5 and shares["test"] == 1 / 3 and shares["train"] == 0.4


# --------------------------------------------------------------------------- Arm R (X2)


@pytest.fixture
def process_flags(monkeypatch):
    """JepaArm applies the process flags and seeds the global RNGs; put both back."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    b = torch.backends
    flags = (
        b.cudnn.benchmark,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        b.cuda.matmul.fp32_precision,
        b.cudnn.fp32_precision,
    )
    rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    yield
    bench, det, warn_only, mm_prec, cudnn_prec = flags
    b.cudnn.benchmark = bench
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    b.cuda.matmul.fp32_precision = mm_prec
    b.cudnn.fp32_precision = cudnn_prec
    torch.set_rng_state(rng[0])
    np.random.set_state(rng[1])
    random.setstate(rng[2])


def _rand_sha(run_dir: Path) -> str:
    enc = _encoder(0)
    enc.load_state_dict(torch.load(run_dir / "primary.pt", weights_only=True)["encoder"])
    return encoder_sha256(enc)


def _notes(run_dir: Path) -> list[dict]:
    path = run_dir / "events.jsonl"
    if not path.exists():
        return []
    events = [json.loads(line) for line in path.read_text().splitlines()]
    return [e for e in events if e["kind"] == "note"]


def test_rand_encoder_matches_jepa_init(world, monkeypatch, process_flags):
    # A T17, C §6 item 14: Arm R's encoder is Arm P's step-0 encoder for the same (c, k).
    from jepa_mu.train import jepa as tj
    from jepa_mu.train.jepa import JepaArm

    monkeypatch.setattr(tj, "load_recipe", tiny_recipe)
    data = load_train_data("forda", "forda", world.data_root)
    init_sha = {}
    for k in (0, 1):
        cfg = dataclasses.replace(world.cfg(f"p2-forda-b1-jepa-s{k}"), lr=1e-3)
        arm = JepaArm(cfg, data, device=CPU, fresh=True)
        jdir = world.runs / cfg.run.run_id
        jdir.mkdir()
        # as train.loop writes it (loop.py:523)
        write_weights(jdir / "init.pt", {n: m.state_dict() for n, m in arm.modules().items()})
        init_sha[k] = encoder_sha256(arm.encoder)

    for k in (0, 2):  # seed 2 has no p2-forda-b1-jepa-s2 run: no note, no error
        cfg = world.cfg(f"p2-forda-b1-rand-s{k}")
        run_dir = world.runs / cfg.run.run_id
        run_dir.mkdir()
        path = stage.build_rand_primary(cfg, run_dir, device=CPU, data_root=world.data_root)
        assert path == run_dir / "primary.pt"
        assert set(torch.load(path, weights_only=True)) == {"encoder"}

    r0, r2 = world.runs / "p2-forda-b1-rand-s0", world.runs / "p2-forda-b1-rand-s2"
    assert _rand_sha(r0) == init_sha[0]
    assert _rand_sha(r0) != init_sha[1]  # k' != k
    assert _rand_sha(r2) not in init_sha.values()
    [note] = _notes(r0)
    assert note["what"] == "rand_init_equal" and note["equal"] is True
    assert note["jepa_run"] == "p2-forda-b1-jepa-s0"
    assert _notes(r2) == []


# --------------------------------------------------------------------------- refusals


def _ready_rand(world: World) -> tuple[Path, object]:
    """Arm R end to end: its primary, its summary, the real GPU stage on the CPU."""
    run_dir, cfg = make_run(world, R0)
    stage.build_rand_primary(cfg, run_dir, device=CPU, data_root=world.data_root)
    stage.gpu_stage(run_dir, cfg, device=CPU, beat=lambda f: None, data_root=world.data_root)
    return run_dir, cfg


def test_cpu_stage_refusals(world, monkeypatch, capsys):
    run_dir, cfg = _ready_rand(world)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # a visible GPU
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 3
    assert "CUDA_VISIBLE_DEVICES" in capsys.readouterr().err
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert stage.cpu_stage(run_dir, cfg, threads=None) == 3  # G-A13: None is refused
    assert stage.cpu_stage(run_dir, cfg, threads=1) == 3  # Minor 6: only the pin itself
    assert stage.cpu_stage(run_dir, cfg, threads=True) == 3
    fd = try_exclusive_lock(run_dir / ".run.lock")  # a second stage (or the child) holds it
    try:
        assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 3
    finally:
        os.close(fd)
    assert not (run_dir / rio.STAGED).exists()
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0  # nothing else was wrong
    assert len(staged(run_dir)) == 15  # linear 9 + 3, knn 3


# --------------------------------------------------------------------------- the GPU stage


def _gpu(world: World, run_dir: Path, cfg, beat=lambda f: None) -> dict:
    return stage.gpu_stage(run_dir, cfg, device=CPU, beat=beat, data_root=world.data_root)


def test_gpu_stage_skips_complete_cache(world, monkeypatch):
    run_dir, cfg = make_run(world, P1)
    masks = []
    real_views = stage.audit_views

    def views_spy(*a, on_masks, **kw):
        return real_views(*a, on_masks=lambda m: masks.append(m) or on_masks(m), **kw)

    monkeypatch.setattr(stage, "audit_views", views_spy)
    first = _gpu(world, run_dir, cfg)
    assert first["checkpoints"]["primary"]["extracted"] is True
    d = cache_dir(run_dir, "primary")
    assert (d / "audit.npz").is_file()
    meta = (d / "meta.json").read_bytes()
    assert json.loads(meta)["weights_sha256"] == sha256_file(run_dir / "primary.pt")
    # Minor 8: audit.json's digests are of the masks audit_views used, one per view, which are
    # A T8's one-draw masks at seeds 1001 and 1002 (n = len(medprobe), RD-A4).
    [used] = masks
    audit = json.loads((d / "audit.json").read_text())
    assert audit["val_masks_digest"] == [val_masks_digest(ValMasks((v,))) for v in used.draws]
    n = audit["n"]
    spec = MASK_SPECS[cfg.run.pool_slug]
    assert audit["val_masks_digest"] == [
        val_masks_digest(build_val_masks(spec, n, n_draws=1, seed_base=s, batch=AUDIT_BATCH))
        for s in AUDIT_MASK_SEEDS
    ]

    for name in ("encode_pooled", "encode_tokens", "audit_views", "load_eval_split"):
        monkeypatch.setattr(stage, name, _no_fit)
    t0 = time.monotonic()
    again = _gpu(world, run_dir, cfg)
    elapsed = time.monotonic() - t0
    assert again["checkpoints"]["primary"]["extracted"] is False
    assert (d / "meta.json").read_bytes() == meta
    rec = json.loads((run_dir / stage.GPU_STAGE_FILE).read_text())
    assert rec == again and set(rec["checkpoints"]) == {"primary"}
    # R-T27b (R5): a skip-only second call adds its own wall time to the first's, never lowers it
    assert first["wall_s"] < again["wall_s"] <= first["wall_s"] + elapsed


def test_gpu_stage_skip_verifies_the_cache_bytes(world, monkeypatch):
    # Minor 2: a complete-looking cache whose array no longer hashes to meta.json is not
    # skipped: it is re-extracted, and the re-extraction (same weights, same splits) reproduces
    # the recorded bytes, so the G-A5 check passes and the cache is whole again.
    run_dir, cfg = make_run(world, P1)
    _gpu(world, run_dir, cfg)
    d = cache_dir(run_dir, "primary")
    good, meta = (d / "val.npy").read_bytes(), (d / "meta.json").read_bytes()
    (d / "val.npy").write_bytes(good[:-4] + b"\0\0\0\0")
    rec = _gpu(world, run_dir, cfg)
    assert rec["checkpoints"]["primary"]["extracted"] is True
    assert (d / "val.npy").read_bytes() == good
    assert (
        json.loads((d / "meta.json").read_bytes())["array_sha256"]
        == json.loads(meta)["array_sha256"]
    )


def test_data_root_is_required(world):
    # R-T27d: no default data root on the GPU side, so a forgotten one cannot read <repo>/data.
    run_dir, cfg = make_run(world, R0)
    with pytest.raises(TypeError, match="data_root"):
        stage.build_rand_primary(cfg, run_dir, device=CPU)
    with pytest.raises(TypeError, match="data_root"):
        stage.load_encoder(run_dir, cfg, "primary", device=CPU)
    with pytest.raises(TypeError, match="data_root"):
        stage.gpu_stage(run_dir, cfg, device=CPU, beat=lambda f: None)


def test_time_eval_split_load(world, monkeypatch):
    """R-T21a: the phase smoke's timing hook. On the fake FordA it returns the real load's wall
    seconds as a positive float; what ``load_eval_split`` returned is no longer referenced once
    the hook returns (a stand-in result, watched by a weak reference)."""
    import weakref

    cfg = world.cfg(P1)
    seconds = stage.time_eval_split_load(cfg, world.data_root)
    assert type(seconds) is float and seconds > 0

    class Splits:  # stands in for EvalSplits, which holds the test tensors
        pass

    refs, seen = [], []

    def load_eval_split(c, data_root):
        seen.append((c.run.run_id, data_root))
        splits = Splits()
        refs.append(weakref.ref(splits))
        return splits

    monkeypatch.setattr(stage, "load_eval_split", load_eval_split)
    assert type(stage.time_eval_split_load(cfg, world.data_root)) is float
    assert seen == [(P1, world.data_root)]
    assert refs[0]() is None  # dropped inside the hook: nothing of the test split escapes


class _FakeClock:
    """``runner.run``'s ``time`` with a settable ``monotonic`` (everything else is the real one)."""

    def __init__(self) -> None:
        self.t = 1000.0

    def monotonic(self) -> float:
        return self.t

    def __getattr__(self, name):
        return getattr(time, name)


def test_heartbeat_inside_extraction_and_attentive_fit(world, monkeypatch):
    """R-T27a: the real rate-limited beat writer (60 s) against a fake slow fit whose every epoch
    takes 61 s gets at least one written beat per epoch of every probe seed; the data load is
    bracketed by beats and every extraction chunk beats; the CPU fit runs under the pin (Minor 7).
    """
    from jepa_mu.runner import run as run_mod

    run_dir, cfg = make_run(world, P0)
    write_status(run_dir, state="evaluating")
    clock = _FakeClock()
    monkeypatch.setattr(run_mod, "time", clock)
    writes = []
    real_merge = run_mod._merge_write

    def merge(*a, **kw):
        writes.append(clock.t)
        return real_merge(*a, **kw)

    monkeypatch.setattr(run_mod, "_merge_write", merge)
    writer = run_mod.beat_writer(run_dir, 60.0)
    log = []

    def beat(fields):
        log.append("beat")
        writer(fields)

    real_load, real_tokens, real_fit = (
        stage.load_eval_split,
        stage.encode_tokens,
        stage.run_protocol,
    )

    def load(*a, **kw):
        log.append("load")
        return real_load(*a, **kw)

    def tokens(*a, on_batch, **kw):
        return real_tokens(*a, on_batch=lambda: log.append("batch") or on_batch(), **kw)

    per_epoch = []

    def slow_fit(*a, on_epoch, threads, **kw):
        assert threads == CPU_PROBE_THREADS  # Minor 7: the CPU attentive fit is pinned too

        def epoch():
            clock.t += 61.0  # this epoch took 61 s
            before = len(writes)
            on_epoch()
            per_epoch.append(len(writes) - before)

        return real_fit(*a, on_epoch=epoch, threads=threads, **kw)

    monkeypatch.setattr(stage, "load_eval_split", load)
    monkeypatch.setattr(stage, "encode_tokens", tokens)
    monkeypatch.setattr(stage, "run_protocol", slow_fit)
    rec = _gpu(world, run_dir, cfg, beat=beat)

    assert len(per_epoch) == PROBE_EPOCHS * len(PROBE_SEEDS)
    assert min(per_epoch) >= 1  # a beat written in every epoch
    i = log.index("load")
    assert log[i - 1] == "beat" and log[i + 1] == "beat"  # the first window is bracketed
    batches = [j for j, x in enumerate(log) if x == "batch"]
    assert len(batches) == len(SPLITS)  # one chunk per split at these sizes
    assert all(log[j + 1] == "beat" for j in batches)
    assert rec["attentive"]["chosen_lr"] is not None


def test_attentive_missing_reextracts_tokens_and_fits(world, monkeypatch):
    # Minor 11 (positive case): the cache stands but the attentive record is gone (a crash after
    # the cache, before the fit). The tokens are re-extracted, their pooled bytes reproduce the
    # cache (G-A5 passes), the cache is not rewritten, and the fit runs to the same result.
    run_dir, cfg = make_run(world, P0)
    first = _gpu(world, run_dir, cfg)
    d = cache_dir(run_dir, "primary")
    meta = (d / "meta.json").read_bytes()
    doc = json.loads((run_dir / stage.GPU_STAGE_FILE).read_text())
    _write(run_dir / stage.GPU_STAGE_FILE, doc | {"attentive": None})
    seen = []
    real_tokens = stage.encode_tokens
    monkeypatch.setattr(
        stage, "encode_tokens", lambda *a, **kw: seen.append(1) or real_tokens(*a, **kw)
    )
    again = _gpu(world, run_dir, cfg)
    assert len(seen) == len(SPLITS)
    assert again["checkpoints"]["primary"]["extracted"] is False
    assert (d / "meta.json").read_bytes() == meta
    assert again["attentive"] == first["attentive"]
    assert again["wall_s"] > doc["wall_s"]


def test_p0_rerun_reuses_the_attentive_record(world, monkeypatch):
    # Minor 3 + Minor 11: gpu_stage.json is written after each checkpoint, so a crash in hfix
    # keeps the primary's attentive record; the next call refits nothing for the primary, and a
    # third call is a pure skip that still carries the record. wall_s only grows.
    run_dir, cfg = make_run(world, P0)
    real_ckpt = stage._gpu_checkpoint

    def crash_in_hfix(rd, c, summary, ckpt, **kw):
        if ckpt == "hfix":
            raise KeyboardInterrupt("the child died in the hfix checkpoint")
        return real_ckpt(rd, c, summary, ckpt, **kw)

    monkeypatch.setattr(stage, "_gpu_checkpoint", crash_in_hfix)
    with pytest.raises(KeyboardInterrupt):
        _gpu(world, run_dir, cfg)
    crashed = json.loads((run_dir / stage.GPU_STAGE_FILE).read_text())
    assert set(crashed["checkpoints"]) == {"primary"} and crashed["attentive"]["chosen_lr"]
    monkeypatch.setattr(stage, "_gpu_checkpoint", real_ckpt)

    monkeypatch.setattr(stage, "run_protocol", _no_fit)  # the record is reused, never refit
    resumed = _gpu(world, run_dir, cfg)
    assert resumed["attentive"] == crashed["attentive"]
    assert resumed["checkpoints"]["primary"]["extracted"] is False
    assert resumed["checkpoints"]["hfix"]["extracted"] is True
    for name in ("encode_pooled", "encode_tokens", "audit_views", "load_eval_split"):
        monkeypatch.setattr(stage, name, _no_fit)
    third = _gpu(world, run_dir, cfg)
    assert third["attentive"] == crashed["attentive"]
    assert not any(third["checkpoints"][c]["extracted"] for c in ("primary", "hfix"))
    assert crashed["wall_s"] < resumed["wall_s"] < third["wall_s"]


def test_gpu_stage_refuses_token_sha_mismatch(world, monkeypatch):
    # G-A5: tokens live in RAM only, so a P seed-0 grid primary whose attentive fit is missing
    # re-extracts them; the pooled bytes of that pass must be the cached ones, or the stage
    # refuses (a determinism failure), leaving the cache and its meta as they were.
    run_dir, cfg = make_run(world, P0)
    # a complete cache of these weights on these splits, whose bytes no extraction gives
    craft_cache(run_dir, split_sha256=load_eval_split(cfg, world.data_root).split_sha256)
    craft_audit(run_dir)
    meta = (cache_dir(run_dir, "primary") / "meta.json").read_bytes()
    monkeypatch.setattr(stage, "run_protocol", _no_fit)
    with pytest.raises(stage.DeterminismFailure, match="train"):
        stage.gpu_stage(run_dir, cfg, device=CPU, beat=lambda f: None, data_root=world.data_root)
    assert (cache_dir(run_dir, "primary") / "meta.json").read_bytes() == meta
    assert not (run_dir / stage.GPU_STAGE_FILE).exists()


# --------------------------------------------------------------------------- sweeps (X9)


def test_sweep_point_records(world, monkeypatch):
    # P: the truncation features, probe seed 0 only, test never read; the count is the max
    # over the 3 probe LRs of val_correct[lr][0].
    run_dir, cfg = make_run(world, P_SWEEP)
    assert stage.plan_checkpoints(cfg, _summary(cfg)) == ("primary",)
    monkeypatch.setattr(stage, "load_eval_split", _no_fit)  # the test split is never read
    rec = _gpu(world, run_dir, cfg)
    assert rec["n_val"] == SIZES["val"] and rec["checkpoints"]["primary"]["extracted"] is True
    # R-T27e: the one cache, features/primary/ with the split set (train, val), meta.json last
    names = sorted(p.relative_to(run_dir).as_posix() for p in (run_dir / "features").rglob("*"))
    want = ["train.npy", "train_y.npy", "val.npy", "val_y.npy", "meta.json"]
    assert names == sorted(["features/primary", *(f"features/primary/{n}" for n in want)])
    assert read_meta(run_dir, "primary")["split_sizes"] == {"train": 300, "val": 40}
    meta = (cache_dir(run_dir, "primary") / "meta.json").read_bytes()
    with monkeypatch.context() as m:  # a second call is a verified skip
        m.setattr(stage, "encode_pooled", _no_fit)
        assert _gpu(world, run_dir, cfg)["checkpoints"]["primary"]["extracted"] is False
    assert (cache_dir(run_dir, "primary") / "meta.json").read_bytes() == meta

    seen = []
    real = stage.run_protocol

    def spy(z, y, n_classes, key, **kw):
        assert "test" not in z and "test" not in y
        res = real(z, y, n_classes, key, **kw)
        seen.append((kw, res))
        return res

    monkeypatch.setattr(stage, "run_protocol", spy)
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0
    [(kw, res)] = seen
    assert kw["use_test"] is False and tuple(kw["probe_seeds"]) == (0,)
    point = read_point_record(run_dir)
    assert point.val_correct == {lr: res.val_correct[lr][0] for lr in PROBE_LRS}
    assert point.count == max(res.val_correct[lr][0] for lr in PROBE_LRS)
    assert point.n_val == SIZES["val"] and point.finite and point.lr == 1e-3
    assert not (run_dir / rio.STAGED).exists()  # a sweep has no rows (D24)
    doc = json.loads((run_dir / stage.GPU_STAGE_FILE).read_text())
    _write(run_dir / stage.GPU_STAGE_FILE, doc | {"n_val": SIZES["val"] - 1})
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 3  # not the cache's

    # S: the count behind the head's val_metric, read from train_log.csv's repr cell.
    s_dir, s_cfg = make_run(world, S_SWEEP)
    assert stage.plan_checkpoints(s_cfg, _summary(s_cfg)) == ()
    n_val, k = SIZES["val"], 27
    cell = repr(k / n_val)
    log = (
        encode_csv_line(("epoch", "val_metric"))
        + encode_csv_line(("1", ""))
        + encode_csv_line(("2", cell))
    )
    (s_dir / "train_log.csv").write_bytes(log)
    # R-T27d: n_val is the GPU stage's record, so the CPU stage reads no data root
    assert stage.cpu_stage(s_dir, s_cfg, threads=CPU_PROBE_THREADS) == 3  # not recorded yet
    assert _gpu(world, s_dir, s_cfg)["n_val"] == n_val
    assert not (s_dir / "features").exists()  # an S point extracts nothing
    assert stage.cpu_stage(s_dir, s_cfg, threads=CPU_PROBE_THREADS) == 0
    point = read_point_record(s_dir)
    assert point.count == round(float(cell) * n_val) == k and point.n_val == n_val
    assert point.count / point.n_val == float(cell)  # bitwise
    assert point.val_correct is None and point.finite and point.stopped_by == "compute_cap"

    def logged(value: str) -> None:
        (s_dir / "train_log.csv").write_bytes(
            encode_csv_line(("epoch", "val_metric")) + encode_csv_line(("2", value))
        )

    # Minor 5: the value must be an integer count of the recorded n_val, in [0, n_val]
    for bad in (repr(41 / 40), repr(-1 / 40), "0.123"):
        logged(bad)
        assert stage.cpu_stage(s_dir, s_cfg, threads=CPU_PROBE_THREADS) == 3
    # S whose truncation value is non-finite (logged empty): finite False, count 0.
    logged("")
    assert stage.cpu_stage(s_dir, s_cfg, threads=CPU_PROBE_THREADS) == 0
    point = read_point_record(s_dir)
    assert not point.finite and point.count == 0


# --------------------------------------------------------------------------- RD-C2 / I2


def test_hfix_diverged_stages_six_rows(world, monkeypatch):
    cfg = world.cfg(P0)  # seed 0 diverged after its plateau decision: no hfix.pt
    summary = _summary(cfg, stopped_by="diverged", epochs_trained=40, gpu_s=150.0, hfix_path=None)
    run_dir, cfg = make_run(world, P0, summary=summary)
    assert not (run_dir / "hfix.pt").exists()
    assert stage.plan_checkpoints(cfg, summary) == ("primary", "hfix")

    loaded = []
    real = stage.load_encoder
    monkeypatch.setattr(
        stage,
        "load_encoder",
        lambda rd, c, ckpt, **kw: loaded.append(ckpt) or real(rd, c, ckpt, **kw),
    )
    rec = stage.gpu_stage(run_dir, cfg, device=CPU, beat=lambda f: None, data_root=world.data_root)
    assert loaded == ["primary"]  # nothing is extracted for the diverged hfix
    assert rec["checkpoints"]["hfix"] == {"hfix_diverged": True}
    assert not (run_dir / "features" / "hfix").exists()

    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0
    rows = staged(run_dir)
    hfix = [r for r in rows if r["checkpoint"] == "hfix"]
    assert len(hfix) == 6 and all(r["note"] == "hfix_diverged" for r in hfix)
    assert all(r["value"] == "" and r["stopped_by"] == "diverged" for r in hfix)
    assert len([r for r in rows if r["checkpoint"] == "primary"]) == 29
    expected = rio.expected_rows(P0, kind="final", hfix=True, hfix_diverged=True)
    assert len(rows) == len(expected) and not rio.missing_rows(rows, expected)


# --------------------------------------------------------------------------- ladder item 2


def _dropped_p0(world: World):
    """P0 as ladder item 2 re-emits it: ``eval.attentive: false`` under amendment 2 (RD-C6)."""
    grid_config(world.root, P0, amendment=2, attentive=False)
    return make_run(world, P0)


def test_expected_rows_without_attentive(world):
    # RD-C6: with the bit false, a P seed-0 final expects its 44 rows less the 12 attentive slots
    # (9 val + 3 test top-1); nothing else changes. The bit exists only on that run, so a false
    # bit on any other run is refused, not ignored.
    full = rio.expected_rows(P0, kind="final", hfix=True)
    dropped = rio.expected_rows(P0, kind="final", hfix=True, attentive=False)
    assert dropped == {k for k in full if k[1] != "attentive"} and len(dropped) == 44 - 12
    assert len(rio.expected_rows(P0, kind="final", hfix=False, attentive=False)) == 29 - 12
    diverged = rio.expected_rows(P0, kind="final", hfix=True, hfix_diverged=True, attentive=False)
    assert len(diverged) == 29 + 6 - 12
    for run_id, kind, hfix in (
        (P1, "final", False),
        (S0, "final", False),
        (R0, "rand", False),
        ("p6-cifar100-b3-jepa-s0", "anchor", True),
    ):
        assert rio.expected_rows(run_id, kind=kind, hfix=hfix, attentive=True) == (
            rio.expected_rows(run_id, kind=kind, hfix=hfix)
        )
        with pytest.raises(ValueError, match="attentive"):
            rio.expected_rows(run_id, kind=kind, hfix=hfix, attentive=False)
    # the rows a stage run on the CPU fixture stages are exactly that set: complete
    run_dir, cfg = _dropped_p0(world)
    assert cfg.attentive is False
    stage.gpu_stage(run_dir, cfg, device=CPU, beat=lambda f: None, data_root=world.data_root)
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0
    rows = staged(run_dir)
    assert len(rows) == len(dropped) and not rio.missing_rows(rows, dropped)
    assert not any(r["endpoint"] == "attentive" for r in rows)


def test_gpu_stage_skips_attentive_when_dropped(world, monkeypatch):
    # RD-C6: the GPU stage fits no attentive probe and extracts no tokens for a run whose bit is
    # false; gpu_stage.json's attentive is None and the primary sidecar has no attentive block.
    run_dir, cfg = _dropped_p0(world)

    def no_attentive(*a, **kw):
        raise AssertionError("the attentive probe is dropped (ladder item 2)")

    monkeypatch.setattr(stage, "_fit_attentive", no_attentive)
    monkeypatch.setattr(stage, "encode_tokens", no_attentive)
    rec = _gpu(world, run_dir, cfg)
    assert rec["attentive"] is None and set(rec["checkpoints"]) == {"primary", "hfix"}
    assert json.loads((run_dir / stage.GPU_STAGE_FILE).read_text())["attentive"] is None
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0
    side = json.loads(stage.sidecar_path(run_dir, "primary").read_text())
    assert "attentive" not in side and side["linear"] is not None and "audit" in side


# --------------------------------------------------------------------------- sidecars (G-A15)


def test_sidecar_contents(world):
    run_dir, cfg = make_run(world, P0)
    rec = stage.gpu_stage(run_dir, cfg, device=CPU, beat=lambda f: None, data_root=world.data_root)
    n_params = AttentiveProbe(D, C).n_params
    assert rec["attentive"]["n_params"] == n_params and rec["wall_s"] > 0
    assert stage.cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS) == 0

    side = json.loads(stage.sidecar_path(run_dir, "primary").read_text())
    assert stage.sidecar_path(run_dir, "primary") == run_dir / "eval" / "primary.json"
    assert {"null_p999", "null_degenerate", "mrr", "top1", "flagged", "n"} <= set(side["audit"])
    assert isinstance(side["audit"]["null_degenerate"], bool)
    assert side["attentive"]["n_params"] == n_params
    assert set(side["attentive"]["val_correct"]) == {repr(lr) for lr in PROBE_LRS}
    assert side["threads"] == CPU_PROBE_THREADS and side["eval_commit"] == git_head(REPO)
    meta = cache_dir(run_dir, "primary") / "meta.json"
    assert side["cache_meta_sha256"] == hashlib.sha256(meta.read_bytes()).hexdigest()
    assert len(side["linear"]["test_correct"]) == 3 and side["linear"]["n_val"] == SIZES["val"]
    assert "s_head_test_top1" not in side
    hfix = json.loads(stage.sidecar_path(run_dir, "hfix").read_text())
    assert hfix["linear"] is not None and "audit" not in hfix and "attentive" not in hfix

    # The rows of the attentive endpoint are the GPU stage's results, read back exactly.
    rows = [r for r in staged(run_dir) if r["endpoint"] == "attentive"]
    att = rec["attentive"]
    vals = {(r["probe_lr"], r["probe_seed"]): r for r in rows if r["metric"] == "val_top1_acc"}
    for lr in PROBE_LRS:
        for ps, c in enumerate(att["val_correct"][repr(lr)]):
            assert float(vals[(repr(lr), str(ps))]["value"]) == c / SIZES["val"]

    # Arm S: the trained head on the pooled test cache, on the CPU.
    s_dir, s_cfg = make_run(world, S0)
    arrays = craft_cache(s_dir)
    assert stage.cpu_stage(s_dir, s_cfg, threads=CPU_PROBE_THREADS) == 0
    head = torch.load(s_dir / "primary.pt", weights_only=True)["head"]
    logits = torch.from_numpy(arrays["test"]) @ head["weight"].T + head["bias"]
    want = int((logits.argmax(1).numpy() == arrays["test_y"]).sum()) / SIZES["test"]
    side = json.loads(stage.sidecar_path(s_dir, "primary").read_text())
    assert math.isclose(side["s_head_test_top1"], want, rel_tol=0, abs_tol=1e-12)
    assert "audit" not in side and "attentive" not in side


# --------------------------------------------------------------------------- the CLI (R21)


def _tree_bytes(path: Path) -> dict[str, bytes]:
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_stage_cli_root(world, monkeypatch):
    # Minor 10: the config is read from the --root tree (a spy, not a claim about the repo's
    # own configs/runs, which Task 23 fills), and nothing is written under the repository.
    run_dir, _ = _ready_rand(world)
    roots = []
    real_read = stage.read_frozen_config

    def read(run_id, *, root):
        roots.append(root)
        return real_read(run_id, root=root)

    monkeypatch.setattr(stage, "read_frozen_config", read)
    before = _tree_bytes(REPO / "results")
    assert stage.main(["cpu", str(run_dir), "--root", str(world.root)]) == 0
    assert roots == [world.root]
    rows = staged(run_dir)
    assert len(rows) == 15 and {r["run_id"] for r in rows} == {R0}
    assert {r[k] for r in rows for k in LAUNCH} == set(LAUNCH.values())  # the first start's
    assert _tree_bytes(REPO / "results") == before
    side = json.loads(stage.sidecar_path(run_dir, "primary").read_text())
    assert side["threads"] == CPU_PROBE_THREADS


def test_stage_cli_usage(world):
    with pytest.raises(SystemExit) as e:
        stage.main(["cpu"])
    assert e.value.code == 2
    missing = world.runs / "p2-forda-b1-jepa-s2"  # no config at the root: a usage error
    missing.mkdir()
    assert stage.main(["cpu", str(missing), "--root", str(world.root)]) == 2


# --------------------------------------------------------------------------- P7


QUEUE_HEADER = "order,run_id,kind,depends_on,max_resumes,budget_category\n"


def _queue(world: World, *run_ids: str) -> None:
    queues = world.root / "configs" / "queues"
    queues.mkdir(exist_ok=True)
    rows = "".join(f"{i},{r},train,,3,row4/ts-p\n" for i, r in enumerate(run_ids))
    (queues / "p2-x.csv").write_text(QUEUE_HEADER + rows)
    (queues / "p7.csv").write_text(QUEUE_HEADER + "0,p7-reeval,bench,,1,uncharged\n")  # not p2-p6


def test_reeval_runs_done_runs_with_missing_rows(world, monkeypatch):
    # P7: cpu_stage for every done run with missing rows, over the phase queues' train rows.
    _queue(world, R0, P1, P_SWEEP)
    for run_id in (R0, P1, P_SWEEP):
        run_dir, _ = make_run(world, run_id)
        write_status(run_dir, state="done" if run_id != P1 else "running")
    called, committed = [], []
    monkeypatch.setattr(stage, "cpu_stage", lambda rd, cfg, **kw: called.append(rd.name) or 0)
    monkeypatch.setattr(
        stage, "_commit_and_gc", lambda rd, csv, where, *, commit: committed.append(commit) or 0
    )

    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert called == [R0] and committed == [True]  # P1 is not done; a sweep has no rows
    assert stage.reeval("p6", runs_root=world.runs, root=world.root) == 2


def test_reeval_commits_collects_and_is_idempotent(world, monkeypatch):
    # R-T27c: P7 commits what it stages (its queue is one bench row, so nothing else would) and
    # then collects the run as the queue's GC does; a second P7 is a no-op on committed rows.
    # The collection drops the training checkpoints too (user decision §9.6): an Arm R run has
    # none, so this one is given a trained final's three.
    run_dir, _ = _ready_rand(world)
    write_status(run_dir, state="done")
    _queue(world, R0)
    results_csv = world.root / "results" / "results.csv"
    ckpts = ["ckpt/last.pt", "ckpt/best.pt", "ckpt/prev.pt"]
    (run_dir / "ckpt").mkdir()
    for rel in ckpts:
        (run_dir / rel).write_bytes(b"x" * 8)

    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    committed = rio.read_results(results_csv)
    assert len(committed) == 15 and {r["run_id"] for r in committed} == {R0}
    assert not list((run_dir / "features").glob("*/*.npy"))  # gc_cache: the arrays went
    assert (cache_dir(run_dir, "primary") / "meta.json").is_file()  # meta stays
    assert not any((run_dir / rel).exists() for rel in ckpts)
    assert (run_dir / "primary.pt").is_file()  # Arm R's weights stay
    events = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    [gc] = [e for e in events if e["kind"] == "gc"]
    assert gc["source"] == stage.SOURCE and "features/primary/train.npy" in gc["paths"]
    assert gc["paths"][-3:] == ckpts and gc["bytes"] == 3 * 8
    assert read_status(run_dir)["state"] == "gc"

    before = results_csv.read_bytes()
    monkeypatch.setattr(stage, "cpu_stage", _no_fit)
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert results_csv.read_bytes() == before


def test_reeval_gc_refusal_is_a_refusal(world, monkeypatch, tmp_path, capsys):
    # X96 review I1: a checkpoint the collection rule refuses (a symlinked ckpt/last.pt) makes P7
    # exit 3, as a conflict does, so the queue blocks its bench row and halts. It is not a crash
    # (exit 1) that the queue would retry. Nothing is deleted, and the run stays done. A second
    # P7 (rows committed by the first) refuses again, through the GC-only path.
    run_dir, _ = _ready_rand(world)
    write_status(run_dir, state="done")
    _queue(world, R0)
    target = tmp_path / "elsewhere.pt"
    target.write_bytes(b"precious")
    (run_dir / "ckpt").mkdir()
    (run_dir / "ckpt" / "best.pt").write_bytes(b"best")
    (run_dir / "ckpt" / "last.pt").symlink_to(target)
    arrays = cached_arrays(run_dir)
    assert arrays

    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 3
    assert "refused: gc refused: " in capsys.readouterr().err
    assert len(rio.read_results(world.root / "results" / "results.csv")) == 15  # committed
    assert cached_arrays(run_dir) == arrays and (run_dir / "ckpt" / "best.pt").is_file()
    assert target.read_bytes() == b"precious" and (run_dir / "ckpt" / "last.pt").is_symlink()
    assert read_status(run_dir)["state"] == "done"
    monkeypatch.setattr(stage, "cpu_stage", _no_fit)
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 3
    assert cached_arrays(run_dir) == arrays and read_status(run_dir)["state"] == "done"


def test_reeval_conflict_halts_and_config_error_is_usage(world, monkeypatch):
    # R-T27c: a conflict with committed rows (DuplicateKeyError) exits 3 and halts P7 before the
    # next run; the run stays done (no GC). Minor 9: a config that does not read exits 2.
    first, _ = _ready_rand(world)
    second, cfg2 = make_run(world, "p2-forda-b1-rand-s1")
    stage.build_rand_primary(cfg2, second, device=CPU, data_root=world.data_root)
    _gpu(world, second, cfg2)
    for d in (first, second):
        write_status(d, state="done")
    _queue(world, R0, "p2-forda-b1-rand-s1")

    def conflict(run_dir, results_csv):
        raise DuplicateKeyError("key exists with different values")

    called = []
    real_cpu = stage.cpu_stage
    monkeypatch.setattr(stage, "commit_staged", conflict)
    monkeypatch.setattr(
        stage, "cpu_stage", lambda rd, cfg, **kw: called.append(rd.name) or real_cpu(rd, cfg, **kw)
    )
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 3
    assert called == [R0]  # halted: the second run is never evaluated
    assert read_status(first)["state"] == "done" and list((first / "features").glob("*/*.npy"))

    orphan = world.runs / "p2-forda-b1-jepa-s2"  # done, but no config under the root
    orphan.mkdir()
    write_status(orphan, state="done")
    _queue(world, "p2-forda-b1-jepa-s2")
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 2


def test_reeval_collects_a_committed_leftover(world, monkeypatch):
    # Fix round 2 (Minor): a crash between commit_staged and the GC leaves a done run whose rows
    # are all committed but whose arrays are still on disk. The next P7 collects it (GC only:
    # no stage, nothing staged or committed again); a third P7 has nothing left to do.
    run_dir, _ = _ready_rand(world)
    write_status(run_dir, state="done")
    _queue(world, R0)
    results_csv = world.root / "results" / "results.csv"
    real_gc = stage.gc_run
    monkeypatch.setattr(stage, "gc_run", _no_fit)  # the "crash": committed, never collected
    with pytest.raises(AssertionError):
        stage.reeval("p7", runs_root=world.runs, root=world.root)
    assert len(rio.read_results(results_csv)) == 15 and cached_arrays(run_dir)
    assert read_status(run_dir)["state"] == "done"
    before = results_csv.read_bytes()

    gcs = []
    monkeypatch.setattr(stage, "gc_run", lambda rd, **kw: gcs.append(kw) or real_gc(rd, **kw))
    monkeypatch.setattr(stage, "cpu_stage", _no_fit)  # GC only
    monkeypatch.setattr(stage, "commit_staged", _no_fit)
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert gcs == [{"source": stage.SOURCE}]
    assert not cached_arrays(run_dir) and read_status(run_dir)["state"] == "gc"
    assert results_csv.read_bytes() == before
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert len(gcs) == 1  # collected runs are left alone


def test_reeval_marks_a_committed_run_without_arrays_gc(world, monkeypatch):
    # A crash inside gc_run after the unlinks but before state gc leaves a done, fully committed
    # run with no arrays; the next P7 finishes the collection (state gc), staging nothing.
    run_dir, _ = _ready_rand(world)
    write_status(run_dir, state="done")
    _queue(world, R0)
    results_csv = world.root / "results" / "results.csv"
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0  # stages, commits, GCs
    write_status(run_dir, state="done")  # the crash: arrays gone, state never reached gc
    assert not cached_arrays(run_dir)
    before = results_csv.read_bytes()
    monkeypatch.setattr(stage, "cpu_stage", _no_fit)
    monkeypatch.setattr(stage, "commit_staged", _no_fit)
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert read_status(run_dir)["state"] == "gc" and results_csv.read_bytes() == before


def test_reeval_reads_a_dropped_attentive_bit(world, monkeypatch):
    # Minor 1 (RD-C6): P7 reads each run's expected rows with its config's eval.attentive. A P
    # seed-0 final re-emitted by ladder item 2 commits 44 - 12 rows; were the bit ignored, P7
    # would count its 12 attentive slots missing and stage it again, forever.
    run_dir, cfg = _dropped_p0(world)
    _gpu(world, run_dir, cfg)
    write_status(run_dir, state="done")
    _queue(world, P0)
    results_csv = world.root / "results" / "results.csv"
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0  # stages, commits, GCs
    committed = rio.read_results(results_csv)
    assert len(committed) == 44 - 12 and not any(r["endpoint"] == "attentive" for r in committed)
    write_status(run_dir, state="done")  # as after a crash inside gc_run
    before = results_csv.read_bytes()
    monkeypatch.setattr(stage, "cpu_stage", _no_fit)  # complete: nothing to stage
    monkeypatch.setattr(stage, "commit_staged", _no_fit)
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert read_status(run_dir)["state"] == "gc" and results_csv.read_bytes() == before


def test_reeval_evaluates_a_run_id_once(world, monkeypatch):
    # Fix round 2 (Minor): a run id listed in two phase queues is evaluated and committed once.
    run_dir, _ = _ready_rand(world)
    write_status(run_dir, state="done")
    _queue(world, R0)
    queues = world.root / "configs" / "queues"
    (queues / "p3-y.csv").write_text(QUEUE_HEADER + f"0,{R0},train,,3,row4/ts-p\n")
    called = []
    real_cpu = stage.cpu_stage
    monkeypatch.setattr(
        stage, "cpu_stage", lambda rd, cfg, **kw: called.append(rd.name) or real_cpu(rd, cfg, **kw)
    )
    assert stage.reeval("p7", runs_root=world.runs, root=world.root) == 0
    assert called == [R0]
    assert len(rio.read_results(world.root / "results" / "results.csv")) == 15
