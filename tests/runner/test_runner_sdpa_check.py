"""The SDPA bitwise check (``runner.sdpa_check``, ``tools/sdpa_bitwise.py``; Task X100).

The check is the smoke's measurement of what the attention kernel's determinism warning leaves
open: is a shape's attention forward+backward bitwise reproducible? On CUDA that is the evidence
(results/determinism/2026-11-21-sdpa-cuda/). Here it runs on the CPU only, where torch uses a
different kernel (``_scaled_dot_product_flash_attention_for_cpu``), so these tests check the
plumbing, not the CUDA claim: a tiny real shape passes, injected noise is caught (a check that
cannot fail would make ``bitwise_ok`` vacuous), the phase filter picks the phase's shapes, and the
tool refuses the GPU without its confirmation. They read the committed run configs and queue
files (the smoke's own view of a phase), never ``prereg/``, and assert nothing about
``results/cells.csv``'s notes, so a later amendment that re-emits configs moves both sides
together. The real shape is selected by what it is, ``(pool_slug, backbone, arm)``, not by its
id, which gains a ``__v0`` suffix if a re-emit gives it a second variant.
"""

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jepa_mu.runner import sdpa_check as sc
from jepa_mu.runner import smoke
from jepa_mu.train import jepa as tj
from jepa_mu.utils.seeding import CUBLAS_WORKSPACE_CONFIG

REPO = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
ANCHOR_B1 = ("cifar100", "b1", "jepa")  # P6's b1 anchor: 6 configs to read, T = 64, attention


@pytest.fixture(autouse=True)
def process_state(monkeypatch):
    """The check sets the process flags and environment and seeds the global RNGs (as training
    does); put all of it back."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    b = torch.backends
    flags = (
        b.cudnn.benchmark,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        b.cuda.matmul.allow_tf32,
        b.cudnn.allow_tf32,
    )
    rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    yield
    bench, det, warn_only, mm_tf32, cudnn_tf32 = flags
    b.cudnn.benchmark = bench
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32 = mm_tf32, cudnn_tf32
    torch.set_rng_state(rng[0])
    np.random.set_state(rng[1])
    random.setstate(rng[2])


def _shape(phase: str, key: tuple[str, str, str]) -> dict:
    """The phase's first variant of the shape ``key = (pool_slug, backbone, arm)``."""
    shapes, _ = sc.enumerate_shapes(phases=(phase,))
    return next(s for s in shapes if (s["pool_slug"], s["backbone"], s["arm"]) == key)


def test_a_tiny_shape_is_bitwise_reproducible_on_the_cpu(tmp_path):
    """The CLI end to end on one real shape at a small batch: exit 0, one ``ran`` record that is
    bitwise ok in both tests, with the evidence fields the CUDA run kept (distinct hashes, the
    profiled SDPA ops, the isolated-attention test, the warnings)."""
    out, sid = tmp_path / "result.json", _shape("p6", ANCHOR_B1)["id"]
    rc = sc.main(["--device", "cpu", "--phase", "p6", "--only", sid, "--batch", "4",
                  "--repeats", "2", "--out", str(out)])  # fmt: skip
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert rc == sc.EXIT_OK == doc["exit_code"]
    assert (doc["device"], doc["phases"], doc["repeats"]) == ("cpu", ["p6"], 2)
    (r,) = doc["shapes"]
    assert (r["id"], r["pool_slug"], r["backbone"], r["arm"]) == (sid, *ANCHOR_B1)
    assert (r["status"], r["bitwise_ok"], r["distinct_hashes"]) == ("ran", True, 1)
    assert r["isolated_sdpa_ok"] is True and r["isolated_sdpa"]
    assert all(i["bitwise_ok"] and i["distinct_hashes"] == 1 for i in r["isolated_sdpa"])
    assert r["batch_is_real"] is False and r["batch"] == 4 and r["probe_pass_matches"] is True
    # the CPU's own kernel ran (the plumbing; the CUDA run records _flash_attention_backward)
    assert any(k.endswith("flash_attention_for_cpu_backward") for k in r["sdpa_ops_profiled"])
    assert isinstance(r["warnings"], list)
    assert doc["summary"]["not_ok"] == [] and doc["summary"]["errors"] == []
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("cells", ["missing", "a-dropped-column"])
def test_a_cells_csv_cross_check_failure_is_a_note(tmp_path, monkeypatch, cells):
    """Review M3: the ``results/cells.csv`` cross-check gives notes, never errors. A missing file,
    or a column a later grid re-emit dropped, is recorded as one note, and the check itself still
    runs and passes; it must not become ``fatal_error`` and exit 2, which would leave every
    attention shape of the phase's smoke with no record."""
    bad = tmp_path / "cells.csv"
    if cells == "a-dropped-column":  # no micro_batch_P / micro_batch_S
        bad.write_text("cell_id,dataset,backbone,in_grid,role\nc1,cifar100,b1,true,anchor\n",
                       encoding="utf-8")  # fmt: skip
    real = sc.repo_path
    monkeypatch.setattr(sc, "repo_path",
                        lambda rel: bad if str(rel) == "results/cells.csv" else real(rel))  # fmt: skip
    out, sid = tmp_path / "result.json", _shape("p6", ANCHOR_B1)["id"]
    rc = sc.main(["--device", "cpu", "--phase", "p6", "--only", sid, "--batch", "4",
                  "--repeats", "2", "--out", str(out)])  # fmt: skip
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert "fatal_error" not in doc and rc == sc.EXIT_OK == doc["exit_code"], doc.get("fatal_error")
    (note,) = doc["enumeration"]["cells_csv_notes"]
    error = "FileNotFoundError" if cells == "missing" else "KeyError: 'micro_batch_P'"
    assert note.startswith("cells.csv cross-check skipped: ") and error in note
    assert [r["status"] for r in doc["shapes"]] == ["ran"]


def test_the_negative_control_is_detected(monkeypatch):
    """Noise injected into the model's loss, then into the attention output, differs on every
    pass (a seeded generator, never the global RNG): the model-level test and the isolated SDPA
    test both report it. A harness that could not see this would make ``bitwise_ok`` vacuous."""
    shape = _shape("p6", ANCHOR_B1)
    g = torch.Generator().manual_seed(0)

    def noise():
        return 1 + 1e-4 * torch.rand((), generator=g)

    real_loss = tj.jepa_per_sample_loss
    monkeypatch.setattr(tj, "jepa_per_sample_loss", lambda *a, **k: real_loss(*a, **k) * noise())
    r = sc.run_shape(shape, CPU, 3, 4)
    assert (r["status"], r["bitwise_ok"], r["distinct_hashes"]) == ("ran", False, 3)
    first = r["differences"][0]
    assert first["n_tensors_differ"] > 1  # the loss and the gradients
    assert {d["tensor"] for d in first["first"]} >= {"loss"}
    monkeypatch.setattr(tj, "jepa_per_sample_loss", real_loss)

    real_sdpa = F.scaled_dot_product_attention
    monkeypatch.setattr(F, "scaled_dot_product_attention",
                        lambda q, k, v, *a, **kw: real_sdpa(q, k, v, *a, **kw) * noise())  # fmt: skip
    sig = {"group": "encoder", "q_shape": [4, 3, 64, 64], "dtype": "torch.float32"}
    iso = sc.isolated_sdpa(sig, CPU, lambda: torch.autocast("cpu", enabled=False), 3)
    assert (iso["bitwise_ok"], iso["distinct_hashes"]) == (False, 3)
    monkeypatch.setattr(F, "scaled_dot_product_attention", real_sdpa)
    clean = sc.isolated_sdpa(sig, CPU, lambda: torch.autocast("cpu", enabled=False), 3)
    assert (clean["bitwise_ok"], clean["distinct_hashes"]) == (True, 1)


@pytest.mark.parametrize("phase", sc.GRID_PHASES)
def test_the_phase_filter_selects_the_phase_shapes(phase):
    """``--phase`` reads only ``configs/runs/{phase}-*.yaml`` and yields exactly the model shapes
    the phase's smoke trains (``runner.smoke.smoke_shapes``, from the phase's queue): the smoke
    checks the phase's shapes, no more and no fewer. Every grid phase, P5 (the first production
    run of the step) included: a queue that diverged from its configs would otherwise show only
    in that phase's CUDA smoke, as "no record" (review M7)."""
    shapes, source = sc.enumerate_shapes(phases=(phase,))
    assert source["phases"] == [phase]
    assert source["n_configs_read"] == len(
        list((REPO / "configs" / "runs").glob(f"{phase}-*.yaml"))
    )
    assert shapes and all(s["phases"] == [phase] for s in shapes)
    assert all(s["config"].startswith(f"configs/runs/{phase}-") for s in shapes)
    assert {(s["pool_slug"], s["backbone"], s["arm"]) for s in shapes} == set(
        smoke.smoke_shapes(phase)
    )
    assert len({s["id"] for s in shapes}) == len(shapes)


def test_the_phase_filter_refuses_a_phase_without_grid_shapes(tmp_path, capsys):
    """P1 (pilots, no grid kinds) and P7 (trains nothing) have no shape to check: refused, in the
    library and on the command line (exit 2, nothing written)."""
    for phase in ("p1", "p7"):
        with pytest.raises(ValueError, match="phase"):
            sc.enumerate_shapes(phases=(phase,))
        with pytest.raises(SystemExit) as e:
            sc.main(["--device", "cpu", "--phase", phase, "--out", str(tmp_path / "x.json")])
        assert e.value.code == 2
    assert not (tmp_path / "x.json").exists()
    assert not torch.cuda.is_initialized()


def _tool():
    spec = importlib.util.spec_from_file_location("tool_sdpa", REPO / "tools" / "sdpa_bitwise.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tool_is_a_thin_entrypoint_that_refuses_cuda_without_confirm(monkeypatch, capsys):
    """``tools/sdpa_bitwise.py`` parses the module's own options plus ``--i-confirm-gpu`` (it uses
    the GPU, ruling R1) and hands the rest to ``runner.sdpa_check``; nothing runs here."""
    tool = _tool()
    seen = []
    monkeypatch.setattr(sc, "run_cli", lambda args: seen.append(args) or 0)
    with pytest.raises(SystemExit) as e:
        tool.main(["--phase", "p5", "--out", "x.json"])  # cuda is the default device
    assert e.value.code == 2 and "--i-confirm-gpu" in capsys.readouterr().err
    assert seen == []
    assert tool.main(["--device", "cpu", "--phase", "p5", "--out", "x.json"]) == 0
    assert tool.main(["--phase", "p5", "--out", "x.json", "--i-confirm-gpu"]) == 0
    assert [(a.device, a.phase) for a in seen] == [("cpu", ["p5"]), ("cuda", ["p5"])]
    assert not torch.cuda.is_initialized()
