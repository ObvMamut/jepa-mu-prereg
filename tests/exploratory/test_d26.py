"""D26 (``docs/paper/exploratory-plan.md`` §6b, the D26 note): the GPU re-measurement of Arm P's
mask-draw share, E5's reading G.

Exploratory (pre-declared 2026-11-30); never a verdict. The script lives under ``docs/`` (E3's
precedent), so it is loaded by path. Everything here runs on the CPU (``CUDA_VISIBLE_DEVICES=""``,
the conftest guard). The real measurement is the controller's, on the GPU.

What the tests pin, and the production change each one catches:

* **The share arithmetic and W1's schema.** The per-step share is ``100 x mask_ms / step_ms`` of
  the same step; each ``stat`` row is that statistic over the measured steps (warm-up excluded),
  with W1's own median, mean and nearest-rank p90. The file has W1's header byte for byte and
  W1's three ``stat`` rows per cell, and E5's own loader (``e5.read_fractions``, imported from
  ``e5.py`` by path) accepts a 24-cell file and reads back each cell's median share. A dry run's
  file is one E5 can never accept.
* **The wrapper is transparent.** Wrapped and unwrapped, ``mask_indices`` returns the same index
  tensors and leaves the mask generator in the same state, and the real loop trains the same
  weights, logs the same rows and ends with the same mask-stream position. The wrapped objects
  are restored, also after an exception. The per-step brackets partition the trainer's own
  GPU-seconds charge.
* **The CUDA-only bookkeeping, without a GPU**: with ``torch.cuda.Event`` replaced by a host-timed
  stand-in, each record's step is its own bracket's event pair, the pairs sum to the meter's
  per-epoch totals, and the exposed draw lies between the draw and the bracket; one GPU reading
  goes through the sidecar's own parser (``monitor.gpu_log.parse_sample``). These were written
  after the script (characterization), not red first.
* **The budget guard**: a cell whose estimate would pass the cap is refused before it starts; a
  running cell is killed at the cap; an unfinished attempt is charged.
* **The refusals** (exit 2): CUDA hidden without ``--cpu-dry-run``, an ``--out`` in the
  repository's ``results/``, ``runs/`` or ``configs/``, a cell that is not a grid cell or has no
  config.
* **A CPU dry run** of two real grid configs over fake data, 2 steps each, writes
  ``steps_raw.csv``, ``env.json`` and the dry-run share file, and a second call measures nothing
  again.
"""

import csv
import dataclasses
import importlib.util
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "train"))  # the trainer tests' tiny harness

from test_train_jepa import (  # noqa: F401
    cfg_for,
    one_thread,
    process_state,
    tiny,
    tiny_data,
    train,
    weights_equal,
)

from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.train import jepa as tj
from jepa_mu.train import loop as tl
from jepa_mu.train.checkpoint import GpuSecondsMeter
from jepa_mu.train.data import BATCH, mask_indices

SCRIPT = REPO / "docs" / "paper" / "exploratory" / "d26" / "remeasure.py"
E5_SCRIPT = REPO / "docs" / "paper" / "exploratory" / "e5" / "e5.py"
W1 = REPO / "docs" / "paper" / "exploratory" / "w1"
CPU = torch.device("cpu")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


d26 = _load("d26_remeasure", SCRIPT)
e5 = _load("e5_for_d26", E5_SCRIPT)
_DATA = _load("_d26_data_fakes", REPO / "tests" / "train" / "test_train_data.py")


def grid_cells() -> list[str]:
    with (REPO / "results" / "cells.csv").open(newline="") as f:
        return [r["cell_id"] for r in csv.DictReader(f) if r["in_grid"] == "true"]


def doc(cell: str, masks, steps, *, warmup: int = 0) -> dict:
    """A cell document as the child writes it, with only what the aggregation reads."""
    assert len(masks) == len(steps)
    return {
        "cell_id": cell,
        "warmup": warmup,
        "records": [
            {"k": k, "mask_ms": m, "step_ms": s} for k, (m, s) in enumerate(zip(masks, steps))
        ],
    }


def child_logs(out: Path) -> str:
    return "\n".join(p.read_text(errors="replace")[-3000:] for p in (out / "logs").glob("*.log"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- share arithmetic


def test_the_share_is_mask_over_step_of_the_same_step():
    assert d26.step_share_pct(5.0, 100.0) == 5.0
    assert d26.cap_inflation_pct(5.0, 100.0) == 100.0 * 5.0 / 95.0
    for m, s in ((0.0, 50.0), (49.999, 50.0)):
        assert 0.0 <= d26.step_share_pct(m, s) < 100.0
    for m, s in ((50.0, 50.0), (60.0, 50.0), (-1.0, 50.0), (1.0, 0.0), (math.nan, 50.0)):
        with pytest.raises(ValueError):
            d26.step_share_pct(m, s)


def test_cell_stats_are_w1s_statistics_over_the_measured_steps():
    """Warm-up steps are excluded; each stat is taken per column, and the share's stat is the
    stat of the per-step shares (paired), which here differs from the ratio of the medians."""
    masks = [50.0, 50.0, 1.0, 2.0, 3.0, 4.0, 10.0]  # two warm-up steps first
    steps = [60.0, 60.0, 100.0, 10.0, 100.0, 100.0, 100.0]
    stats = d26.cell_stats(doc("forda__b1", masks, steps, warmup=2))
    m, s = masks[2:], steps[2:]
    shares = [100.0 * a / b for a, b in zip(m, s)]
    infl = [100.0 * a / (b - a) for a, b in zip(m, s)]
    assert set(stats) == {"median", "mean", "p90"}
    assert stats["median"] == {
        "mask_ms": statistics.median(m),
        "step_ms": statistics.median(s),
        "share_pct": statistics.median(shares),
        "inflation_pct": statistics.median(infl),
    }
    assert stats["mean"]["share_pct"] == statistics.fmean(shares)
    ranked = sorted(shares)  # W1's nearest-rank p90: index round(0.9 * (n - 1))
    assert stats["p90"]["share_pct"] == ranked[round(0.9 * (len(ranked) - 1))]
    assert stats["median"]["share_pct"] != 100.0 * statistics.median(m) / statistics.median(s)


def test_cell_stats_refuse_a_cell_without_measured_steps():
    with pytest.raises(ValueError, match="measured"):
        d26.cell_stats(doc("forda__b1", [1.0, 1.0], [10.0, 10.0], warmup=2))


def synthetic_docs() -> list[dict]:
    out = []
    for i, cell in enumerate(grid_cells()):
        masks = [1.0 + 0.1 * i + 0.01 * j for j in range(11)]
        steps = [100.0 + 3.0 * i + (j % 4) for j in range(11)]
        out.append(doc(cell, masks, steps, warmup=1))
    return out


def test_the_share_file_has_w1s_schema_and_passes_e5s_own_loader(tmp_path):
    docs = synthetic_docs()
    assert len(docs) == 24  # the 8 datasets x b1-b3; the cifar100 anchor has no Arm S
    path = tmp_path / d26.FRACTIONS
    path.write_bytes(d26.fractions_bytes(docs, {}, dry_run=False))

    w1_header = (W1 / "bench_fractions_pcore.csv").read_text("utf-8").splitlines()[0]
    assert path.read_text("utf-8").splitlines()[0] == w1_header
    w1_stats = {r["stat"] for r in read_csv(W1 / "bench_fractions_pcore.csv")}
    rows = read_csv(path)
    by_cell: dict[str, set[str]] = {}
    for r in rows:
        by_cell.setdefault(f"{r['slug']}__{r['backbone']}", set()).add(r["stat"])
        assert r["p_source"] == d26.P_SOURCE
    assert by_cell == {c: w1_stats for c in grid_cells()}

    shares = e5.read_fractions(path)  # E5's loader and validator, unchanged
    assert set(shares) == set(grid_cells())
    for d in docs:
        want = d26.cell_stats(d)["median"]["share_pct"]
        assert shares[d["cell_id"]] == float(repr(want)) / 100.0
        assert 0.0 <= shares[d["cell_id"]] < 1.0


def test_the_share_file_keeps_w1s_arm_s_reference_column(tmp_path):
    """``step_S_ms`` is W1's: Arm S's training step from ``throughput_ref.csv`` (informational;
    E5 does not read it). A cell without a reference leaves it empty."""
    docs = synthetic_docs()[:2]
    path = tmp_path / "f.csv"
    path.write_bytes(d26.fractions_bytes(docs, {docs[0]["cell_id"]: 123.5}, dry_run=False))
    rows = read_csv(path)
    assert {f"{r['slug']}__{r['backbone']}" for r in rows[:3]} == {docs[0]["cell_id"]}
    assert {r["step_S_ms"] for r in rows[:3]} == {"123.5"}
    assert {r["step_S_ms"] for r in rows[3:]} == {""}


def test_a_dry_run_share_file_is_never_one_e5_accepts(tmp_path):
    assert d26.FRACTIONS_DRY != d26.FRACTIONS
    path = tmp_path / d26.FRACTIONS_DRY
    path.write_bytes(d26.fractions_bytes(synthetic_docs(), {}, dry_run=True))
    rows = read_csv(path)
    assert rows and all(r["dry_run"] == "True" for r in rows)
    assert not any(r["stat"] == "median" for r in rows)
    assert e5.read_fractions(path) == {}  # no median row: E5 refuses every cell (exit 2)


def test_the_steps_table_pairs_mask_and_step_per_step():
    d = doc("forda__b1", [50.0, 2.0, 3.0], [60.0, 100.0, 50.0], warmup=1)
    d |= {"run_id": "p2-forda-b1-jepa-s0", "spe": 2, "device": "cuda"}
    for r, cpu, exposed in zip(d["records"], (3, 13, None), (None, 1.5, 0.0)):
        r |= {"mask_cpu_ms": r["mask_ms"], "mask_exposed_ms": exposed, "cpu": cpu}
    table = d26.step_rows(d, {"P": {3}, "E": {13}})
    assert [r["measured"] for r in table] == [False, True, True]
    assert [r["epoch"] for r in table] == [1, 1, 2]
    assert [r["epoch_first"] for r in table] == [True, False, True]
    assert [r["share_pct"] for r in table] == [100.0 * 50 / 60, 2.0, 6.0]
    assert [r["core_class"] for r in table] == ["P", "E", None]
    assert list(table[0]) == list(d26.STEP_COLUMNS)


# --------------------------------------------------------------------------- the wrapper


@pytest.mark.parametrize("slug", ["forda", "audiomnist", "adult"])  # ts_span, spec_block, tab
def test_the_wrapper_returns_the_same_masks_and_rng_stream(slug):
    spec = MASK_SPECS[slug]
    rng_u, rng_w = np.random.default_rng(20261203), np.random.default_rng(20261203)
    plain = [mask_indices(spec, rng_u, BATCH) for _ in range(4)]
    assert tj.mask_indices is mask_indices and tl.GpuSecondsMeter is GpuSecondsMeter
    with d26.Instruments(CPU) as ins:
        assert tj.mask_indices is not mask_indices  # the name train_step looks up is wrapped
        assert tl.GpuSecondsMeter is not GpuSecondsMeter
        wrapped = [tj.mask_indices(spec, rng_w, BATCH) for _ in range(4)]
    assert tj.mask_indices is mask_indices and tl.GpuSecondsMeter is GpuSecondsMeter
    for a, b in zip(plain, wrapped, strict=True):
        assert torch.equal(a.ctx, b.ctx) and len(a.tgt) == len(b.tgt)
        assert all(torch.equal(x, y) for x, y in zip(a.tgt, b.tgt, strict=True))
    assert rng_u.bit_generator.state == rng_w.bit_generator.state
    np.testing.assert_array_equal(rng_u.random(16), rng_w.random(16))  # the next draws agree
    assert len(ins.masks) == 4 and all(c.wall_ns > 0 and c.cpu_ns >= 0 for c in ins.masks)


def test_the_wrapped_objects_are_restored_after_an_exception():
    with pytest.raises(RuntimeError, match="boom"), d26.Instruments(CPU):
        raise RuntimeError("boom")
    assert tj.mask_indices is mask_indices and tl.GpuSecondsMeter is GpuSecondsMeter


class _HostEvent:
    """A stand-in for ``torch.cuda.Event`` timed on the host: the CUDA branches' bookkeeping
    (which pair is whose, the exposed event, the per-epoch sum) runs without a GPU."""

    def __init__(self, enable_timing=False):
        assert enable_timing
        self.t = None

    def record(self, stream=None):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return (end.t - self.t) * 1e3


def test_the_cuda_bookkeeping_pairs_each_draw_with_its_bracket(monkeypatch):
    """The CUDA branch (events faked): each record's ``step_ms`` is its own bracket's event pair,
    the brackets sum to the meter's ``epoch_total()`` even though it forgets its pairs, and the
    exposed draw lies between the draw and the bracket."""
    monkeypatch.setattr(torch.cuda, "Event", _HostEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    spec, rng = MASK_SPECS["forda"], np.random.default_rng(0)
    pauses = (0.004, 0.0, 0.008)
    with d26.Instruments("cuda") as ins:
        meter = tl.GpuSecondsMeter(torch.device("cuda"))
        totals = []
        for epoch in range(2):
            for pause in pauses:
                meter.start()
                tj.mask_indices(spec, rng, BATCH)
                time.sleep(pause)
                meter.stop()
            totals.append(meter.epoch_total())
    recs = ins.records()
    assert [r["k"] for r in recs] == list(range(6))
    for i, epoch_total in enumerate(totals):
        s = math.fsum(r["step_ms"] for r in recs[3 * i : 3 * i + 3]) / 1e3
        assert math.isclose(s, epoch_total, rel_tol=1e-9)
    for r, pause in zip(recs, pauses * 2, strict=True):
        assert r["mask_ms"] - 1e-3 <= r["mask_exposed_ms"] <= r["step_ms"]
        assert r["step_ms"] >= r["mask_ms"] + pause * 1e3 - 1e-3


def test_unequal_draws_and_brackets_are_refused():
    with d26.Instruments(CPU) as ins:
        tj.mask_indices(MASK_SPECS["adult"], np.random.default_rng(0), BATCH)
    with pytest.raises(RuntimeError, match="1 mask calls but 0 brackets"):
        ins.records()


def test_gpu_readings_go_through_the_sidecars_parser(monkeypatch):
    """One ``nvidia-smi`` row (the sidecar's fields, ``nounits``) is parsed by
    ``monitor.gpu_log.parse_sample``; a failed query is recorded, not raised."""
    from jepa_mu.monitor import gpu_log
    from jepa_mu.runner import env as runner_env

    row = "2026/12/03 17:00:00.125, 71, 98, 34.52, 1747, Active, Not Active, Not Active, 2011"
    values = dict(zip(gpu_log.GPU_FIELDS, row.split(", "), strict=True))
    monkeypatch.setattr(runner_env, "nvidia_query", lambda fields: {f: values[f] for f in fields})
    got = d26.gpu_sample()
    assert got == gpu_log.parse_sample(row, gpu_log.read_ac_online())
    assert (got["temperature_gpu"], got["clocks_sm_mhz"], got["power_draw_w"]) == (71, 1747, 34.52)
    assert got["timestamp_utc"] == "2026-12-03T17:00:00.125Z"

    def fail(fields):
        raise runner_env.NvidiaSmiError("nvidia-smi rc=9")

    monkeypatch.setattr(runner_env, "nvidia_query", fail)
    assert d26.gpu_sample() == {"error": "nvidia-smi rc=9"}
    assert d26.gpu_identity() == {"error": "nvidia-smi rc=9"}


@pytest.mark.usefixtures("tiny", "one_thread")
def test_instruments_change_nothing_the_trainer_computes(tmp_path):
    """The real loop (tiny recipe, CPU twin), wrapped and unwrapped: same weights, same rows,
    same mask-stream position. One record per optimizer step, and the brackets sum to the
    trainer's own ``gpu_s``."""
    cfg, data = cfg_for(max_epochs=2), tiny_data()
    out_u, arm_u = train(cfg, data, tmp_path / "u")
    with d26.Instruments(CPU) as ins:
        out_w, arm_w = train(cfg, data, tmp_path / "w")
    assert arm_w.rng_mask.bit_generator.state == arm_u.rng_mask.bit_generator.state
    for name in ("init.pt", "primary.pt"):
        a = torch.load(tmp_path / "u" / name, weights_only=True)
        b = torch.load(tmp_path / "w" / name, weights_only=True)
        assert weights_equal(a, b), name
    keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS]

    def table(d):
        return [[r[c] for c in keep] for r in read_csv(tmp_path / d / "train_log.csv")]

    assert table("u") == table("w")
    fields = ("stopped_by", "epochs_trained", "steps", "best_epoch")
    assert [getattr(out_w, f) for f in fields] == [getattr(out_u, f) for f in fields]

    recs = ins.records()
    assert len(recs) == out_w.steps == 2 * data.spe
    assert [r["k"] for r in recs] == list(range(out_w.steps))
    assert all(r["step_ms"] > r["mask_ms"] > 0.0 for r in recs)
    assert all(r["mask_exposed_ms"] is None for r in recs)  # a CUDA-only diagnostic
    assert math.isclose(sum(r["step_ms"] for r in recs) / 1e3, out_w.gpu_s, rel_tol=1e-9)


# --------------------------------------------------------------------------- the budget guard


def test_the_budget_guard_refuses_a_cell_past_the_cap():
    """The estimate plus the kill's reserve (SIGTERM grace and one poll) must fit, so a cell
    killed at its limit still ends inside the cap (review M2)."""
    reserve = d26.KILL_GRACE_S + d26.POLL_S
    assert d26.budget_refusal(charged_s=100.0, estimate_s=50.0, cap_s=150.0 + reserve) is None
    why = d26.budget_refusal(charged_s=100.0, estimate_s=50.1, cap_s=150.0 + reserve)
    assert why is not None and f"{150.0 + reserve:g}" in why
    assert d26.budget_refusal(charged_s=100.0, estimate_s=50.0, cap_s=150.0) is not None
    assert d26.estimate_cell_s(step_ref_ms=100.0, warmup=20, steps=200) == pytest.approx(
        d26.SETUP_ALLOWANCE_S + 220 * 0.1 * d26.STEP_MARGIN
    )


def test_the_ledger_charges_finished_and_unfinished_attempts(tmp_path):
    cells = tmp_path / "cells"
    cells.mkdir()
    led = d26.Ledger(tmp_path / "budget.jsonl")
    a = led.start("forda__b1", estimate_s=100.0)
    assert led.charged_s(cells) == 100.0  # a crash left it unfinished: its estimate
    led.end(a, charged_s=42.0, rc=0, cause="done")
    assert led.charged_s(cells) == 42.0
    b = led.start("adult__b1", estimate_s=50.0)
    (cells / "adult__b1.json").write_text(json.dumps({"attempt": b, "child_wall_s": 7.0}))
    assert led.charged_s(cells) == 42.0 + 7.0  # the child finished; its parent did not
    assert d26.Ledger(tmp_path / "budget.jsonl").charged_s(cells) == 49.0  # re-read from disk


def test_a_running_cell_is_killed_at_its_limit(tmp_path):
    argv = [sys.executable, "-I", "-c", "import time; time.sleep(120)"]
    t0 = time.monotonic()
    rc, wall, cause = d26.run_limited(argv, dict(os.environ), tmp_path / "log", limit_s=1.0)
    assert cause == "limit" and rc != 0 and 1.0 <= wall < 30.0
    assert time.monotonic() - t0 < 30.0


def test_main_refuses_a_cell_whose_estimate_passes_the_cap(tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run",
            "--max-gpu-h", "1e-6"]  # fmt: skip
    assert d26.main(argv) == d26.EXIT_BUDGET
    assert "budget" in capsys.readouterr().err
    assert not [r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "start"]
    env = json.loads((out / d26.ENV_JSON).read_text())
    assert env["refused"] == ["forda__b1"] and env["complete"] is False and env["cells"] == {}


# --------------------------------------------------------------------------- refusals


def test_cuda_hidden_without_dry_run_is_exit_2(tmp_path, capsys):
    out = tmp_path / "out"
    assert d26.main(["--root", str(REPO), "--out", str(out)]) == d26.EXIT_USAGE
    assert "CUDA" in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize(
    "where",
    ["results/d26", "runs/d26", "configs/d26", "", "configs", "src/d26", "prereg/d26", "data/d26"],
)
def test_an_out_in_the_repositorys_inputs_is_exit_2(where, tmp_path, capsys):
    """Run against a --root in a temp directory, so that a broken guard writes there and never
    into the repository; the code tree's own inputs are checked through the pure function."""
    root = _root_with_final(tmp_path, "p2-forda-b1-jepa-s0", "absent")
    out = root / where if where else root
    existed = out.exists()
    argv = ["--root", str(root), "--out", str(out), "--cpu-dry-run", "--cells", "forda__b1"]
    assert d26.main(argv) == d26.EXIT_USAGE
    assert "--out" in capsys.readouterr().err
    assert out.exists() == existed
    code_tree = d26.REPO_ROOT / where if where else d26.REPO_ROOT
    assert d26.out_refusal(code_tree, root) is not None


def test_an_out_that_is_a_file_is_exit_2(tmp_path, capsys):
    out = tmp_path / "file"
    out.write_text("x")
    argv = ["--root", str(REPO), "--out", str(out), "--cpu-dry-run", "--cells", "forda__b1"]
    assert d26.main(argv) == d26.EXIT_USAGE
    assert "not a directory" in capsys.readouterr().err


def test_a_cell_outside_the_grid_or_without_a_config_is_exit_2(tmp_path, capsys):
    out = tmp_path / "out"
    for cell in ("cifar100__b1", "forda__b4", "nosuch__b1"):
        argv = ["--root", str(REPO), "--out", str(out), "--cpu-dry-run", "--cells", cell]
        assert d26.main(argv) == d26.EXIT_USAGE
        assert "not one of the 24 grid cells" in capsys.readouterr().err
    root = tmp_path / "root"  # the grid's tables, but no run config
    (root / "results").mkdir(parents=True)
    for name in ("cells.csv", "throughput_ref.csv"):
        (root / "results" / name).write_bytes((REPO / "results" / name).read_bytes())
    argv = ["--root", str(root), "--out", str(out), "--cpu-dry-run", "--cells", "forda__b1"]
    assert d26.main(argv) == d26.EXIT_USAGE
    err = capsys.readouterr().err
    assert "p2-forda-b1-jepa-s0.yaml" in err and not out.exists()


# --------------------------------------------------------------------------- the CPU dry run


@pytest.mark.slow
def test_a_cpu_dry_run_of_two_cells_writes_its_tables(tmp_path):
    """Two real grid configs (seed 0, their own derived LR) over fake data, 1 + 2 steps each,
    through the same parent/child path a GPU run takes. Nothing is written under the
    repository's results/, runs/ or configs/."""
    data_root = tmp_path / "data"
    _DATA._fake(data_root, "forda", (1, 500), np.float32, 2)
    _DATA._fake_adult(data_root)
    out = tmp_path / "out"
    cells = ["forda__b1", "adult__b1"]
    argv = ["--root", str(REPO), "--out", str(out), "--data-root", str(data_root),
            "--cells", *cells, "--steps", "2", "--warmup", "1", "--cpu-dry-run"]  # fmt: skip
    before = {d: sorted(os.listdir(REPO / d)) for d in ("results", "configs")}
    runs_existed = (REPO / "runs").exists()
    assert d26.main(argv) == d26.EXIT_OK, child_logs(out)

    raw = read_csv(out / d26.STEPS_RAW)
    assert list(raw[0]) == list(d26.STEP_COLUMNS)
    assert sorted({r["cell_id"] for r in raw}) == sorted(cells) and len(raw) == 2 * 3
    for cell in cells:
        mine = [r for r in raw if r["cell_id"] == cell]
        assert [r["k"] for r in mine] == ["0", "1", "2"]
        assert [r["measured"] for r in mine] == ["False", "True", "True"]
        assert all(r["device"] == "cpu" for r in mine)
        assert all(float(r["step_ms"]) > float(r["mask_ms"]) > 0.0 for r in mine)
        assert all(0.0 < float(r["share_pct"]) < 100.0 for r in mine)

    env = json.loads((out / d26.ENV_JSON).read_text())
    assert env["dry_run"] is True and env["complete"] is True and env["refused"] == []
    assert sorted(env["cells"]) == sorted(cells)
    assert len(env["commit"]) == 40 and env["argv"][1:] == argv
    assert env["torch"] == torch.__version__
    assert env["budget"]["charged_gpu_s"] > 0.0
    assert env["budget"]["max_gpu_h"] == d26.DEFAULT_MAX_GPU_H
    for cell in cells:
        c = env["cells"][cell]
        assert c["run_id"].endswith(f"-{cell.replace('__', '-')}-jepa-s0")
        assert c["outcome"]["stopped_by"] == "max_steps" and c["outcome"]["steps"] == 3
        assert c["settings"]["seed"] == 0 and c["settings"]["micro_batch"] == 256
        assert c["gpu_start"] is None and c["gpu_end"] is None  # no nvidia-smi on a dry run
        assert c["medians"]["share_pct"] > 0.0

    assert not (out / d26.FRACTIONS).exists()
    assert e5.read_fractions(out / d26.FRACTIONS_DRY) == {}
    assert (out / d26.DIGEST).read_text().count("\n") >= 5
    assert any(n.startswith("gpu_start and gpu_end are idle readings") for n in env["notes"])

    summary = read_csv(out / d26.SUMMARY)  # the pre-declared conditions, one row per cell
    assert list(summary[0]) == list(d26.SUMMARY_COLUMNS)
    assert [r["cell_id"] for r in summary] == cells and [r["order"] for r in summary] == ["1", "2"]
    for r in summary:
        medians = env["cells"][r["cell_id"]]["medians"]  # env.json keeps 12 significant digits
        assert float(r["share_median_pct"]) == pytest.approx(medians["share_pct"], rel=1e-11)
        # A step ratio exists only where the root holds the real final (the main checkout does,
        # a fresh worktree does not); a dry run never measures a busy clock.
        final = REPO / "runs" / env["cells"][r["cell_id"]]["run_id"] / "train_summary.json"
        if final.is_file():
            assert float(r["step_ratio"]) > 0.0
        else:
            assert r["step_ratio"] == ""
        assert r["clock_ratio"] == ""

    starts = [r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "start"]
    assert len(starts) == 2
    assert [r["cell_id"] for r in starts] == cells
    for r in starts:
        assert r["launch_checks"] is None  # a dry run makes no nvidia-smi call
        assert len(r["host"]["loadavg"]) == 3 and r["host"]["mem_available_kib"] > 0
    ends = [r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "end"]
    assert [r["accepted"] for r in ends] == [True, True] and all("host" in r for r in ends)
    assert d26.main(argv) == d26.EXIT_OK  # resumed: both cells are done, nothing re-measured
    assert len([r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "start"]) == 2
    assert read_csv(out / d26.STEPS_RAW) == raw

    assert {d: sorted(os.listdir(REPO / d)) for d in ("results", "configs")} == before
    assert (REPO / "runs").exists() == runs_existed


def test_a_cell_measured_with_other_settings_is_refused(tmp_path, capsys):
    out = tmp_path / "out"
    (out / d26.CELLS_DIR).mkdir(parents=True)
    (out / d26.LEDGER).touch()  # an earlier D26 output
    old = {"cell_id": "forda__b1", "warmup": 1, "steps": 5, "dry_run": True,
           "root": str(REPO), "data_root": str(tmp_path / "data")}  # fmt: skip
    (out / d26.CELLS_DIR / "forda__b1.json").write_text(json.dumps(old))
    argv = ["--root", str(REPO), "--out", str(out), "--data-root", str(tmp_path / "data"),
            "--cells", "forda__b1", "--steps", "2", "--warmup", "1", "--cpu-dry-run"]  # fmt: skip
    assert d26.main(argv) == d26.EXIT_USAGE
    assert "other settings" in capsys.readouterr().err


# --------------------------------------------------------------------------- the child's checks


@pytest.mark.usefixtures("tiny", "one_thread")
def test_the_child_refuses_records_that_do_not_partition_the_charge(tmp_path):
    """The real loop's records pass; a bracket off by 1 ms, a lost record, a stop other than
    max_steps, or a draw as long as its bracket is refused (review M6)."""
    data = tiny_data()
    n = 2 * data.spe
    with d26.Instruments(CPU) as ins:
        out, _ = train(cfg_for(max_epochs=3, max_steps=n), data, tmp_path / "w")
    recs = ins.records()
    d26.check_run("tiny", out, recs, n)
    off = [dict(r) for r in recs]
    off[0]["step_ms"] += 1.0
    with pytest.raises(RuntimeError, match="sum to"):
        d26.check_run("tiny", out, off, n)
    with pytest.raises(RuntimeError, match="records"):
        d26.check_run("tiny", out, recs[:-1], n)
    with pytest.raises(RuntimeError, match="max_steps"):
        d26.check_run("tiny", dataclasses.replace(out, stopped_by="epoch_cap"), recs, n)
    long = [dict(r) for r in recs]
    long[1]["mask_ms"] = long[1]["step_ms"]
    with pytest.raises(ValueError, match="no share"):
        d26.check_run("tiny", out, long, n)


# --------------------------------------------------------------------------- what env.json sizes


def test_the_bias_diagnostics_are_summarised_per_cell():
    """Review M5: the exposed share (the bound's slack), the ratio of sums (what scales cap_S)
    and the draw's CPU/wall ratio (preemption), over the measured steps only."""
    d = doc("forda__b1", [9.0, 1.0, 2.0, 4.0], [10.0, 10.0, 20.0, 40.0], warmup=1)
    for r, exposed, cpu in zip(d["records"], [0.5, 1.0, 1.0, 4.0], [9.0, 1.0, 1.0, 4.0]):
        r.update(mask_exposed_ms=exposed, mask_cpu_ms=cpu)
    got = d26.bias_diagnostics(d)
    assert got["share_ratio_of_sums_pct"] == pytest.approx(100.0 * 7.0 / 70.0)
    assert got["exposed_share_median_pct"] == pytest.approx(10.0)  # 10 %, 5 %, 10 %
    assert got["mask_cpu_over_wall_median"] == pytest.approx(1.0)  # 1, 0.5, 1
    for r in d["records"]:
        r["mask_exposed_ms"] = None  # the CPU twin has no exposed draw
    assert d26.bias_diagnostics(d)["exposed_share_median_pct"] is None


def _gpu_rows(path: Path, rows: list[tuple]) -> None:
    from jepa_mu.monitor.gpu_log import GPU_COLUMNS

    lines = [",".join(GPU_COLUMNS)]
    for ts, util, clock, temp, sw in rows:
        lines.append(f"{ts},{temp},{util},30.0,{clock},0x0,{sw},0,100,1")
    path.write_text("\n".join(lines) + "\n")


def test_the_conditions_compare_each_cell_with_its_real_final(tmp_path):
    """I1 (pre-declared): per cell, the mean bracket against the final's gpu_s/steps, the busy
    SM clock against the final's (its gpu_log.csv up to its training's end_utc), and the GPU
    temperature; the final's code commit and driver from its meta.json."""
    run_id = "p2-forda-b1-jepa-s0"
    run = tmp_path / "runs" / run_id
    run.mkdir(parents=True)
    end = "2026-11-30T10:00:30.000Z"
    summary = {"gpu_s": 12.0, "steps": 100, "end_utc": end, "thermal": {"n_busy": 2}}
    (run / "train_summary.json").write_text(json.dumps(summary))
    meta = {"code_commit": "8578bfd" + "0" * 33, "driver": "580.95", "env_fingerprint": "f" * 64}
    (run / "meta.json").write_text(json.dumps(meta))
    _gpu_rows(run / "gpu_log.csv", [
        ("2026-11-30T10:00:00.000Z", 0, 210, 40, 0),  # idle: not read
        ("2026-11-30T10:00:10.000Z", 99, 1400, 70, 0),
        ("2026-11-30T10:00:20.000Z", 98, 1200, 80, 1),
        ("2026-11-30T10:00:40.000Z", 100, 712, 90, 1),  # after training: the GPU stage
    ])  # fmt: skip
    final = d26.final_facts(tmp_path, run_id)
    assert final["mean_bracket_ms"] == 120.0
    assert final["busy"] == {"n_busy": 2, "median_sm_clock_mhz": 1300, "throttle_pct": 50.0,
                             "median_temperature_c": 75.0}  # fmt: skip
    assert (final["code_commit"], final["driver"]) == (meta["code_commit"], "580.95")
    assert final["summary_thermal"] == {"n_busy": 2}
    assert "gpu_log.csv" in final["sources"]["busy"]
    assert d26.final_facts(tmp_path, "p2-forda-b2-jepa-s0") is None

    busy = {"n_busy": 3, "median_sm_clock_mhz": 1625, "throttle_pct": 0.0,
            "median_temperature_c": 61.0}  # fmt: skip
    got = d26.conditions(150.0, busy, final, {"temperature_gpu": 45}, {"temperature_gpu": 66})
    assert got["step_mean_ms"] == 150.0 and got["final_step_mean_ms"] == 120.0
    assert got["step_ratio"] == pytest.approx(1.25) and got["clock_ratio"] == pytest.approx(1.25)
    assert (got["busy_temperature_c"], got["final_busy_temperature_c"]) == (61.0, 75.0)
    assert (got["gpu_temperature_start_c"], got["gpu_temperature_end_c"]) == (45, 66)
    none = d26.conditions(150.0, None, None, None, None)
    assert none["step_ratio"] is None and none["clock_ratio"] is None


# --------------------------------------------------------------------------- the final's copies


def _root_with_final(tmp_path: Path, run_id: str, copies: str) -> Path:
    """A --root with the grid's tables, the real configs (linked, read only) and, for
    ``copies`` "same" or "differ", the final's run-directory copies."""
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    for name in ("cells.csv", "throughput_ref.csv"):
        (root / "results" / name).write_bytes((REPO / "results" / name).read_bytes())
    (root / "configs").symlink_to(REPO / "configs", target_is_directory=True)
    if copies != "absent":
        run = root / "runs" / run_id
        run.mkdir(parents=True)
        cfg = (REPO / "configs" / "runs" / f"{run_id}.yaml").read_bytes()
        (run / "config.yaml").write_bytes(cfg + (b"# edited\n" if copies == "differ" else b""))
        (run / "derived.json").write_bytes(
            (REPO / "configs" / "derived" / f"{run_id}.json").read_bytes()
        )
    return root


@pytest.mark.parametrize("copies", ["same", "absent"])
def test_the_finals_run_copies_are_compared_before_anything_runs(copies, tmp_path):
    """Review M7: the committed config and derived file must be byte-identical to the final's
    run-directory copies (E5's check_run_copies); an absent run directory is recorded."""
    root = _root_with_final(tmp_path, "p2-forda-b1-jepa-s0", copies)
    out = tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run",
            "--max-gpu-h", "1e-6"]  # fmt: skip
    assert d26.main(argv) == d26.EXIT_BUDGET  # planned, then stopped before any launch
    plan = json.loads((out / d26.ENV_JSON).read_text())["plan"]["forda__b1"]
    assert plan["run_copies"] == {"same": "identical", "absent": "absent"}[copies]


def test_a_final_whose_run_copy_differs_is_refused(tmp_path, capsys):
    root = _root_with_final(tmp_path, "p2-forda-b1-jepa-s0", "differ")
    out = tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run"]
    assert d26.main(argv) == d26.EXIT_USAGE
    assert "differs" in capsys.readouterr().err and not out.exists()


# --------------------------------------------------------------------------- the --out guard


def test_a_non_empty_out_that_is_not_a_d26_output_is_refused(tmp_path, capsys):
    """Review M4: an existing directory with files but no D26 ledger (E5's out, say)."""
    out = tmp_path / "e5out"
    out.mkdir()
    (out / "digest.txt").write_text("not D26's\n")
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run"]
    assert d26.main(argv) == d26.EXIT_USAGE
    assert "not an earlier D26 output" in capsys.readouterr().err
    assert sorted(os.listdir(out)) == ["digest.txt"]


def test_a_cell_already_measured_is_never_measured_again(tmp_path, capsys):
    """The pre-declared rule: a cell is re-run only after a mechanical failure. An accepted
    attempt in the ledger whose record has gone is refused, not re-measured."""
    out = tmp_path / "out"
    out.mkdir()
    led = d26.Ledger(out / d26.LEDGER)
    a = led.start("forda__b1", estimate_s=60.0)
    led.end(a, charged_s=20.0, rc=0, cause="exit", accepted=True)
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run"]
    assert d26.main(argv) == d26.EXIT_USAGE
    assert "already measured" in capsys.readouterr().err
    assert len([r for r in led.rows() if r["event"] == "start"]) == 1


# --------------------------------------------------------------------------- exclusivity (I2)


def test_a_second_run_into_the_same_out_is_refused(tmp_path, capsys):
    """I2.1: the parent holds ``<out>/.lock`` for its whole life; a second parent refuses."""
    from jepa_mu.runner.run import try_exclusive_lock

    out = tmp_path / "out"
    out.mkdir()
    (out / d26.LEDGER).touch()
    fd = try_exclusive_lock(out / d26.LOCK)
    assert fd is not None
    try:
        argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run"]
        assert d26.main(argv) == d26.EXIT_USAGE
        err = capsys.readouterr().err
        assert "lock" in err and str(os.getpid()) in err
        assert d26.Ledger(out / d26.LEDGER).rows() == []
    finally:
        os.close(fd)


def test_the_child_holds_the_out_lock_too(tmp_path):
    """The lock's open file is passed to each cell's process, so an orphaned child (its parent
    killed) still holds it and a new parent refuses."""
    from jepa_mu.runner.run import try_exclusive_lock

    fd = try_exclusive_lock(tmp_path / ".lock")
    probe = [sys.executable, "-I", "-c", "import os, sys; os.fstat(int(sys.argv[1]))", str(fd)]
    try:
        rc, _, _ = d26.run_limited(probe, dict(os.environ), tmp_path / "log", limit_s=60.0,
                                   keep_fds=(fd,))  # fmt: skip
        assert rc == 0
        rc, _, _ = d26.run_limited(probe, dict(os.environ), tmp_path / "log", limit_s=60.0)
        assert rc != 0  # without it, the fd is closed in the child
    finally:
        os.close(fd)


def _launcher(result: tuple, calls: list):
    def run(argv, env, log_path, *, limit_s, keep_fds=()):
        calls.append({"argv": list(argv), "limit_s": limit_s, "keep_fds": tuple(keep_fds)})
        return result

    return run


def _baseline_gpu() -> tuple[str, str]:
    fields = json.loads((REPO / "results" / "env_baseline.json").read_text())["fields"]
    return fields["gpu_name"], fields["driver"]


def _fake_power(base: Path, online: str) -> Path:
    supply = base / "power_supply" / "AC"
    supply.mkdir(parents=True)
    (supply / "type").write_text("Mains\n")
    (supply / "online").write_text(f"{online}\n")
    return supply.parent


def _fake_smi(*, pids: str = "", driver: str | None = None):
    """``nvidia-smi`` as PF10 and PF11 call it: the compute apps, and the GPU's name and driver
    (the baseline's unless ``driver`` is given)."""
    name, base_driver = _baseline_gpu()

    def run(argv, **kwargs):
        query = next(a for a in argv if a.startswith("--query-"))
        if query == "--query-compute-apps=pid":
            out = pids
        else:
            assert query == "--query-gpu=name,driver_version", query
            out = f"{name}, {driver or base_driver}\n"
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    return run


@pytest.fixture
def gpu_mode(monkeypatch, tmp_path):
    """The parent's GPU path with every GPU contact faked: CUDA reported visible, the launch
    checks' sysfs and nvidia-smi injected through PreflightContext, the readings stubbed. Each
    test installs its own child launcher."""
    monkeypatch.setattr(d26, "cuda_available", lambda: True)
    monkeypatch.setattr(d26, "gpu_sample", lambda: {"temperature_gpu": 50})
    monkeypatch.setattr(d26, "gpu_identity", lambda: {"name": "fake"})
    fakes = {"power": _fake_power(tmp_path / "ok", "1"), "smi": _fake_smi()}
    real = d26.launch_context

    def context(run_id):
        return dataclasses.replace(real(run_id), sysfs_power=fakes["power"],
                                   nvidia_smi=fakes["smi"])  # fmt: skip

    monkeypatch.setattr(d26, "launch_context", context)
    return fakes


@pytest.mark.parametrize(
    ("pf", "online", "smi"),
    [("PF09", "0", {}), ("PF10", "1", {"pids": "4242\n"}), ("PF11", "1", {"driver": "1.0"})],
)
def test_a_failed_launch_check_stops_the_run_before_the_cell(
    pf, online, smi, gpu_mode, tmp_path, monkeypatch, capsys
):
    """I2.2: the runner's own PF09 (AC power), PF10 (no compute process on the GPU: another
    job, or an orphaned trainer) and PF11 (the env fingerprint, driver and torch included)
    run before each cell; a failure launches nothing, is logged, and stops the run."""
    gpu_mode["power"] = _fake_power(tmp_path / pf, online)
    gpu_mode["smi"] = _fake_smi(**smi)
    calls: list = []
    monkeypatch.setattr(d26, "run_limited", _launcher((0, 1.0, "exit"), calls))
    out = tmp_path / "out"
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "adult__b1"]
    assert d26.main(argv) == d26.EXIT_LAUNCH
    err = capsys.readouterr().err
    assert f"PREFLIGHT-FAIL {pf}" in err and calls == []
    rows = d26.Ledger(out / d26.LEDGER).rows()
    assert [r["event"] for r in rows] == ["launch_refused"] and rows[0]["cell_id"] == "forda__b1"
    assert [ln.split()[1] for ln in rows[0]["lines"]] == [pf]
    env = json.loads((out / d26.ENV_JSON).read_text())
    assert env["launch_check_failed"]["cell_id"] == "forda__b1" and env["complete"] is False
    assert env["not_started"] == ["forda__b1", "adult__b1"]


def test_launch_checks_that_pass_are_recorded_and_the_cell_starts(gpu_mode, tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(d26, "run_limited", _launcher((1, 2.0, "exit"), calls))
    out = tmp_path / "out"
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1"]
    assert d26.main(argv) == d26.EXIT_CELL_FAILED  # the fake child wrote no record
    assert len(calls) == 1 and "--cpu-dry-run" not in calls[0]["argv"]
    assert len(calls[0]["keep_fds"]) == 1  # the out lock goes with the child
    (start,) = [r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "start"]
    assert start["launch_checks"] == {"checks": ["PF09", "PF10", "PF11"], "lines": []}
    (end,) = [r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "end"]
    assert end["accepted"] is False and end["gpu_start"] == {"temperature_gpu": 50}


# --------------------------------------------------------------------------- signals and the cap


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM])
def test_a_hangup_or_terminate_stops_the_parent_cleanly(sig, tmp_path, monkeypatch):
    """I2.3: SIGHUP (a closed terminal or agent shell) is handled like SIGTERM: the running
    cell's attempt is closed in the ledger, the handlers are restored and the lock released."""
    before = signal.getsignal(sig)

    def run(argv, env, log_path, *, limit_s, keep_fds=()):
        assert signal.getsignal(sig) not in (signal.SIG_DFL, signal.SIG_IGN, None), sig
        os.kill(os.getpid(), sig)
        time.sleep(10)
        raise AssertionError("the handler did not stop the parent")

    monkeypatch.setattr(d26, "run_limited", run)
    out = tmp_path / "out"
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "--cpu-dry-run"]
    with pytest.raises(SystemExit) as e:
        d26.main(argv)
    assert e.value.code == 128 + sig
    (end,) = [r for r in d26.Ledger(out / d26.LEDGER).rows() if r["event"] == "end"]
    assert end["cause"] == "interrupted" and end["rc"] is None
    assert signal.getsignal(sig) == before
    from jepa_mu.runner.run import try_exclusive_lock

    fd = try_exclusive_lock(out / d26.LOCK)
    assert fd is not None  # released
    os.close(fd)


def test_a_hangup_ignored_by_the_launcher_stays_ignored(tmp_path, monkeypatch):
    """Under ``nohup`` the launcher asked to survive a hangup; the parent keeps that."""
    seen: list = []

    def run(argv, env, log_path, *, limit_s, keep_fds=()):
        seen.append(signal.getsignal(signal.SIGHUP))
        return (1, 0.1, "exit")

    monkeypatch.setattr(d26, "run_limited", run)
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        argv = ["--root", str(REPO), "--out", str(tmp_path / "out"), "--cells", "forda__b1",
                "--cpu-dry-run"]  # fmt: skip
        assert d26.main(argv) == d26.EXIT_CELL_FAILED
        assert seen == [signal.SIG_IGN] and signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_a_signal_while_a_cell_runs_kills_its_process_group(tmp_path):
    """The real launcher: the handler's SystemExit, raised while it waits, kills the child's
    group before it propagates, so no trainer is left orphaned."""
    pidfile = tmp_path / "pid"
    code = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(120)"
    argv = [sys.executable, "-I", "-c", code, str(pidfile)]
    previous = signal.signal(signal.SIGHUP, d26.stop_on_signal)
    timer = threading.Timer(3.0, os.kill, (os.getpid(), signal.SIGHUP))
    timer.start()
    try:
        with pytest.raises(SystemExit) as e:
            d26.run_limited(argv, dict(os.environ), tmp_path / "log", limit_s=60.0)
    finally:
        timer.cancel()
        signal.signal(signal.SIGHUP, previous)
    assert e.value.code == 128 + signal.SIGHUP
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


def test_a_cell_killed_at_the_cap_is_a_budget_stop(tmp_path, monkeypatch, capsys):
    """Review M2 and M6: the kill starts early enough for its grace to end inside the cap, and
    a cell killed there stops the run with exit 4, not 3."""
    calls: list = []

    def run(argv, env, log_path, *, limit_s, keep_fds=()):
        calls.append(limit_s)
        return (-15, limit_s, "limit")

    monkeypatch.setattr(d26, "run_limited", run)
    out = tmp_path / "out"
    argv = ["--root", str(REPO), "--out", str(out), "--cells", "forda__b1", "adult__b1",
            "--cpu-dry-run", "--max-gpu-h", "0.05"]  # fmt: skip
    assert d26.main(argv) == d26.EXIT_BUDGET
    assert calls == [pytest.approx(0.05 * 3600 - d26.KILL_GRACE_S - d26.POLL_S)]
    assert "killed at the cap" in capsys.readouterr().err
    env = json.loads((out / d26.ENV_JSON).read_text())
    assert env["refused"] == ["forda__b1", "adult__b1"] and env["complete"] is False
