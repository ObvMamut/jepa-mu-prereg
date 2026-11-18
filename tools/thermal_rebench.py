"""One-hour thermal re-bench (ED row 3): measures the thermal discount D that sizes the tabular
epoch caps. A thin wrapper over ``jepa_mu.monitor.rebench``; the logic and the tests live there.

This is a GPU run (about 1 GPU-h of the 300 GPU-h budget), so it refuses to start unless
``--i-confirm-gpu`` is passed. Run it on AC power, from a cold GPU, with nothing else on the GPU:

    uv run --frozen python tools/thermal_rebench.py --i-confirm-gpu

It starts the nvidia-smi sidecar next to its outputs (for the cold SM clock), runs the bench, and
charges the hour to ``results/budget.csv`` as ``row3/rebench``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--i-confirm-gpu",
        action="store_true",
        help="required: acknowledges that this uses the GPU for one hour",
    )
    ap.add_argument("--out-dir", type=Path, default=REPO / "results" / "p1")
    ap.add_argument("--budget", type=Path, default=REPO / "results" / "budget.csv")
    ap.add_argument("--all-log", type=Path, default=REPO / "results" / "gpu_log_all.csv")
    ap.add_argument("--duration-s", type=float, default=3600.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    a = ap.parse_args(argv)
    if not a.i_confirm_gpu:
        ap.error("this is a GPU run (about 1 GPU-h); pass --i-confirm-gpu to start it")

    import torch

    from jepa_mu.monitor.rebench import query_driver, rebench
    from jepa_mu.runner.budget import charge
    from jepa_mu.utils.log import utc_now

    if not torch.cuda.is_available():
        ap.error("CUDA is not available")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    sidecar = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "jepa_mu.monitor.gpu_log",
            "--run-dir",
            str(a.out_dir),
            "--run-id",
            "p1-thermal-rebench",
            "--all-log",
            str(a.all_log),
        ]
    )
    start_utc, t0, outcome, result = utc_now(), time.monotonic(), "failed", None
    try:
        result = rebench(
            a.out_dir,
            duration_s=a.duration_s,
            window_s=a.window_s,
            device=torch.device("cuda"),
            driver=query_driver(),
        )
        outcome = "done"
    except KeyboardInterrupt:
        outcome = "interrupted"
        raise
    finally:
        sidecar.terminate()
        sidecar.wait()
        wall_s = time.monotonic() - t0
        charge(
            a.budget,
            run_id="p1-thermal-rebench",
            attempt=1,
            category="row3/rebench",
            wall_s=wall_s,
            cuda_gpu_s=wall_s,
            start_utc=start_utc,
            end_utc=utc_now(),
            outcome=outcome,
            code_commit=commit,
        )
    print(
        f"D = {result['D']:.4f}  (cold {result['cold_img_s']:.0f} -> late {result['late_img_s']:.0f} img/s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
