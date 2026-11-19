"""A scratch ``--root`` (plan R21) holding the config layers and frozen grid configs (Task 15).

``--root DIR`` points a CPU row at a ``configs/`` + ``results/`` tree that is not the repo's, so a
test (or the rehearsal) never writes the write-once ``configs/derived/`` or the real
``results/``. :func:`make_root` copies the four config layers there; :func:`grid_config` writes
one grid run's frozen layer as the G3 generator will (amendment 1, digest C G-11's horizon per
kind, on the dataset's own ``epoch_cap`` E), typed through the real resolver so a malformed
fixture fails here and not inside the code under test. Grid positions come from
``root/results/cells.csv`` when a test writes one (``fixtures.cells.write_cells``), else the
pre-G3 list.

Import as ``from fixtures.grid_root import ...`` (``tests/`` is on ``sys.path``).
"""

import shutil
from pathlib import Path

from jepa_mu.models.recipes import strict_yaml_load
from jepa_mu.runner.plan import parse_run_id, seed_cell_int
from jepa_mu.runner.resolve import SWEEP_LRS, dump_yaml, from_dict, resolve_dict, to_dict
from jepa_mu.train.stopping import p_sweep_epochs

REPO = Path(__file__).resolve().parents[2]
LAYERS = ("base.yaml", "datasets", "backbones", "arms")
ANCHOR_E = 200  # cifar100's epoch cap (pr:1970)


def make_root(path: Path) -> Path:
    """``path`` holding ``configs/{base.yaml,datasets,backbones,arms}`` copied from the repo,
    an empty ``configs/runs/`` and an empty ``results/``; returns ``path``."""
    configs = path / "configs"
    configs.mkdir(parents=True)
    for name in LAYERS:
        src = REPO / "configs" / name
        if src.is_dir():
            shutil.copytree(src, configs / name)
        else:
            shutil.copyfile(src, configs / name)
    (configs / "runs").mkdir()
    (path / "results").mkdir()
    return path


def copy_p1_config(root: Path, run_id: str) -> Path:
    """The committed P1 config ``run_id``, byte for byte, under ``root/configs/runs``."""
    dst = root / "configs" / "runs" / f"{run_id}.yaml"
    shutil.copyfile(REPO / "configs" / "runs" / f"{run_id}.yaml", dst)
    return dst


def _horizon(kind: str, arm: str, seed: int, e: int) -> tuple[int, int, bool, bool]:
    """(schedule_epochs, max_epochs, plateau_stop, hfix) for a grid kind (digest C G-11)."""
    if kind == "sweep":
        return (e, p_sweep_epochs(e) if arm == "jepa" else 3 * e, False, False)
    if kind == "rand":
        return (e, 0, False, False)
    if arm == "sup":  # S final
        return (e, 3 * e, True, False)
    return (e, e, True, seed == 0)  # P final and anchor: seed 0 continues (amendment 1)


def grid_config(root: Path, run_id: str, *, amendment: int = 1, attentive: bool = True) -> Path:
    """Write ``run_id``'s frozen layer under ``root/configs/runs`` and return its path.

    The kind follows the id: an ``lrA/B/C`` suffix is a sweep point, arm ``rand`` is Arm R, phase
    p6 is the anchor, anything else a final. Values the derived layer supplies stay null (R20):
    a final's ``lr``, Arm S's ``compute_cap_gpu_s``. ``attentive=False`` states ladder item 2's
    ``eval: {attentive: false}`` (RD-C6: a P seed-0 final at amendment >= 2 only).
    """
    rid = parse_run_id(run_id)
    if rid.suffix in SWEEP_LRS:
        kind = "sweep"
    elif rid.arm == "rand":
        kind = "rand"
    elif rid.phase == "p6":
        kind = "anchor"
    else:
        kind = "final"
    configs = root / "configs"
    dataset = strict_yaml_load(configs / "datasets" / f"{rid.dataset}.yaml")["dataset"]
    e = ANCHOR_E if kind == "anchor" else dataset["epoch_cap"]
    schedule, max_epochs, plateau, hfix = _horizon(kind, rid.arm, rid.seed, e)
    lr = {"sweep": SWEEP_LRS.get(rid.suffix), "anchor": 1e-3}.get(kind)
    cells_csv = root / "results" / "cells.csv"
    fields = {
        "run": {
            "run_id": run_id,
            "phase": rid.phase,
            "kind": kind,
            "dataset": rid.dataset,
            "pool_slug": rid.dataset,
            "mu_cell": rid.cell_id,
            "backbone": rid.backbone,
            "arm": rid.arm,
            "seed": rid.seed,
            "suffix": rid.suffix,
            "cell_int": seed_cell_int(rid, cells_csv=cells_csv),
            "pred_init_gain": 1.0,
            "amendment": amendment,
        },
        "lr": lr,
        "compute_cap_gpu_s": None,
        "horizon": {
            "schedule_epochs": schedule,
            "max_epochs": max_epochs,
            "max_steps": None,
            "plateau_stop": plateau,
            "hfix": hfix,
        },
    }
    if not attentive:
        fields["eval"] = {"attentive": False}
    cfg = from_dict(resolve_dict(fields, configs), cells_csv=cells_csv)
    path = configs / "runs" / f"{run_id}.yaml"
    path.write_text(dump_yaml(to_dict(cfg)), encoding="utf-8")
    return path
