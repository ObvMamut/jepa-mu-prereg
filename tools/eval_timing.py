"""R16 eval-timing pass: how long evaluation takes on this machine, measured on the smoke pair.

Row 13 of the compute plan (evaluation) would otherwise enter gate 3 at its planning value,
unmeasured (digest 04 G21). This tool loads both smoke runs' ``primary.pt``
(``p1-cifar100-b1-jepa-s0-mulo`` / ``-muhi``), times pooled feature extraction of the train and
val splits on the GPU and the 9 linear probe fits on the CPU (train -> val), and writes the
seconds to ``results/p1/eval_timing.json``. The timing itself is ``analysis.p1.eval_timing``; this
file only finds the run directories, loads the data once and writes the result. Only seconds are
kept: the probe accuracies are discarded, and the test split is never read (ruling R15).

It is the P1 queue's bench row ``p1-evaltiming``, which depends on both smoke runs. It uses the
GPU (a few minutes), so on CUDA it refuses to start without ``--i-confirm-gpu`` (ruling R1):

    uv run --frozen --offline python -I tools/eval_timing.py --i-confirm-gpu

The queue charges the attempt's wall time to ``row1/eval``; the tool charges nothing itself.
``--budget`` is accepted because the queue passes the ledger path to every bench row, and is
otherwise unused. ``--device cpu`` runs the same pass on the CPU, for tests and rehearsals.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path("results/p1/eval_timing.json")
CUBLAS_WORKSPACE_CONFIG = ":4096:8"  # must be in the environment before torch initializes CUDA


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--i-confirm-gpu",
        action="store_true",
        help="required with --device cuda: acknowledges that this uses the GPU (a few minutes)",
    )
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--data-root", type=Path, default=None, help="default: data/")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--budget", type=Path, default=None, help="accepted from the queue; unused")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.device == "cuda" and not a.i_confirm_gpu:
        ap.error("this times evaluation on the GPU; pass --i-confirm-gpu to start it")
    # Before torch is imported (a no-op for the variables when it already is, as in tests).
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    from jepa_mu.analysis.p1 import eval_timing
    from jepa_mu.data.registry import DEFAULT_DATA_ROOT
    from jepa_mu.runner.p1 import SMOKE_RUN_IDS
    from jepa_mu.runner.queue import git_head
    from jepa_mu.runner.resolve import ConfigError, read_run_config, repo_path
    from jepa_mu.train.data import load_train_data
    from jepa_mu.utils.log import atomic_write_json, utc_now
    from jepa_mu.utils.seeding import apply_process_flags

    runs_root = repo_path(a.runs_root)
    data_root = repo_path(a.data_root) if a.data_root is not None else DEFAULT_DATA_ROOT
    out = repo_path(a.out)

    # Every input is checked before anything is loaded or timed.
    configs = {}
    for run_id in SMOKE_RUN_IDS:
        run_dir = runs_root / run_id
        missing = [n for n in ("config.yaml", "primary.pt") if not (run_dir / n).is_file()]
        if missing:
            print(f"eval_timing: {run_id}: no {' or '.join(missing)} in {run_dir}; has the smoke "
                  "run finished?", file=sys.stderr)  # fmt: skip
            return 1
        try:
            configs[run_id] = read_run_config(run_dir / "config.yaml")
        except ConfigError as e:
            print(f"eval_timing: {run_id}: {e}", file=sys.stderr)
            return 1

    apply_process_flags()  # TF32 off (extraction refuses without it), deterministic kernels
    if a.device == "cuda" and not torch.cuda.is_available():
        print("eval_timing: CUDA is not available", file=sys.stderr)
        return 1
    device = torch.device(a.device)

    data, load_s = {}, {}
    runs = {}
    for run_id, cfg in configs.items():
        key = (cfg.run.pool_slug, cfg.run.dataset)
        if key not in data:  # both smoke runs train on the anchor: loaded once
            t0 = time.perf_counter()
            data[key] = load_train_data(*key, data_root)  # train and val only (R15)
            load_s[key] = time.perf_counter() - t0
        runs[run_id] = eval_timing(runs_root / run_id, data[key], device=device)
        print(f"{run_id}: total {runs[run_id]['total_s']:.1f} s", flush=True)

    (pool, dataset), d = next(iter(data.items()))
    doc = {
        "device": a.device,
        "code_commit": git_head(REPO),
        "written_utc": utc_now(),
        "pool_slug": pool,
        "dataset": dataset,
        "n_train": len(d.train),
        "n_val": len(d.val),
        "data_load_s": sum(load_s.values()),
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, doc)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
