"""``tools/eval_timing.py``: the R16 eval-timing queue row (plan Task 14b; rulings R1, R15, R16).

The tool times, for both smoke runs' ``primary.pt``, pooled extraction of train and val plus the
9 linear CPU probe fits (``analysis.p1.eval_timing``), and writes ``results/p1/eval_timing.json``.
Here it runs on the CPU over two tiny fake smoke run directories (the committed smoke configs, a
b1 encoder built for the anchor tokenizer) and a fake cifar100 split whose ``test.npz`` is
garbage, so any read of the test split would fail (R15). Nothing touches the GPU.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_mu.analysis.p1 import EVAL_TIMING_KEYS
from jepa_mu.data import registry
from jepa_mu.data.tokenizers import TOKENIZER_SPECS
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import load_recipe
from jepa_mu.runner import p1
from jepa_mu.runner import queue as q
from jepa_mu.train.checkpoint import write_weights

REPO = Path(__file__).resolve().parents[2]
SIZES = {"train": 100, "val": 20, "test": 5}  # >= 100 train rows: every cifar100 class present


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tool():
    return _load("tool_eval_timing", REPO / "tools" / "eval_timing.py")


@pytest.fixture
def tool_env(monkeypatch):
    """The tool sets these before importing torch; register them so they are restored."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def _smoke_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Two finished-looking smoke run directories and a fake cifar100 data root."""
    fakes = _load("_train_data_fakes", REPO / "tests" / "train" / "test_train_data.py")
    data_root = tmp_path / "data"
    fakes._fake(data_root, "cifar100", (3, 32, 32), np.float32, 100, sizes=SIZES)
    test_npz = registry.processed_dir("cifar100", fakes.PV, data_root) / "test.npz"
    test_npz.write_bytes(b"not an npz: the test split is never read (R15)")
    runs = tmp_path / "runs"
    for run_id in p1.SMOKE_RUN_IDS:
        d = runs / run_id
        d.mkdir(parents=True)
        shutil.copyfile(REPO / "configs" / "runs" / f"{run_id}.yaml", d / "config.yaml")
        torch.manual_seed(0)
        enc = build_encoder(load_recipe("b1", root=REPO / "configs" / "backbones"),
                            TOKENIZER_SPECS["cifar100"])  # fmt: skip
        write_weights(d / "primary.pt", {"encoder": enc.state_dict()})
    return runs, data_root


ROW = q.QueueRow(3, *p1.EVAL_TIMING_ROW[:2], (), 1, "row1/eval")


def _queue_argv(**ops) -> list[str]:
    """What the queue runs for the row, after ``uv run``: ``python -I tools/eval_timing.py ...``."""
    argv = q.child_command(ROW, **ops)
    return argv[len(q.UV_RUN) :]


def test_bench_command_is_the_tool_and_its_argv_parses(tool):
    """The queue forwards ``--device``, ``--data-root`` and ``--runs-root`` (never the ledger
    path: the tool charges nothing), and the tool's parser takes exactly that argv."""
    argv = _queue_argv(device="cpu", data_root=Path("/d"), runs_root=Path("/r"),
                       budget_path=Path("/b.csv"))  # fmt: skip
    assert argv[:4] == ["python", "-I", "tools/eval_timing.py", "--i-confirm-gpu"]
    args = tool.parser().parse_args(argv[3:])
    assert (args.i_confirm_gpu, args.device) == (True, "cpu")
    assert (args.data_root, args.runs_root) == (Path("/d"), Path("/r"))
    assert "--budget" not in argv
    assert tool.parser().parse_args(_queue_argv()[3:]).device == "cuda"  # the production queue


def test_refuses_the_gpu_without_confirmation(tool, capsys):
    with pytest.raises(SystemExit) as e:
        tool.main(["--device", "cuda"])
    assert e.value.code == 2
    assert "--i-confirm-gpu" in capsys.readouterr().err
    assert not torch.cuda.is_initialized()


@pytest.mark.slow  # 6-13 s here: a torch-importing subprocess, 2 extractions and 18 probe fits
def test_eval_timing_on_cpu(tmp_path):
    """The tool as a ``--device cpu`` queue starts it: the queue's own argv, in its own process
    (so the tool's process-wide torch flags stay there); only ``--out`` is added, to keep the
    result out of the repository."""
    runs, data_root = _smoke_dirs(tmp_path)
    out, budget = tmp_path / "results" / "p1" / "eval_timing.json", tmp_path / "budget.csv"
    env = {
        "HOME": os.environ.get("HOME", str(Path.home())),
        "PATH": os.environ.get("PATH", os.defpath),
        "TZ": "UTC",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "4",
    }
    argv = _queue_argv(device="cpu", data_root=data_root, runs_root=runs, budget_path=budget)
    cmd = [sys.executable, *argv[1:], "--out", str(out)]  # argv[0] is "python"
    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
                       check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["device"] == "cpu" and set(doc["runs"]) == set(p1.SMOKE_RUN_IDS)
    for run_id, t in doc["runs"].items():
        assert set(t) == set(EVAL_TIMING_KEYS), run_id
        assert all(isinstance(v, (int, float)) and v >= 0 for v in t.values()), run_id
        assert t["total_s"] >= t["extract_train_s"] + t["extract_val_s"] + t["probe_fits_s"]
    assert (doc["pool_slug"], doc["dataset"]) == ("cifar100", "cifar100")
    assert doc["data_load_s"] >= 0 and (doc["n_train"], doc["n_val"]) == (100, 20)
    assert len(doc["code_commit"]) == 40
    assert not budget.exists()  # the queue charges the attempt; the tool never does
    assert sorted(p.name for p in out.parent.iterdir()) == ["eval_timing.json"]  # atomic, no tmp


@pytest.mark.usefixtures("tool_env")
def test_missing_primary_is_a_clear_failure(tool, tmp_path, capsys):
    runs, data_root = _smoke_dirs(tmp_path)
    (runs / p1.SMOKE_RUN_IDS[1] / "primary.pt").unlink()
    out = tmp_path / "eval_timing.json"
    rc = tool.main(["--device", "cpu", "--runs-root", str(runs), "--data-root", str(data_root),
                    "--out", str(out)])  # fmt: skip
    assert rc == 1 and not out.exists()
    err = capsys.readouterr().err
    assert p1.SMOKE_RUN_IDS[1] in err and "primary.pt" in err
