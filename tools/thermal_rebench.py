"""One-hour thermal re-bench (ED row 3): measures the thermal discount D that sizes the tabular
epoch caps. A thin wrapper over ``jepa_mu.monitor.rebench``; the logic and the tests live there.

This is a GPU run (about 1 GPU-h of the 300 GPU-h budget), so it refuses to start unless
``--i-confirm-gpu`` is passed. Run it on AC power, from a cold GPU, with nothing else on the GPU:

    uv run --frozen python tools/thermal_rebench.py --i-confirm-gpu

It starts the nvidia-smi sidecar next to its outputs (for the cold SM clock), runs the bench, and
charges the hour to ``results/budget.csv`` as ``row3/rebench`` (run_id ``p1-rebench``). The
duration (3600 s) and the D windows (minutes 0-5 and 40-60) are frozen and not options.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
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
    a = ap.parse_args(argv)
    if not a.i_confirm_gpu:
        ap.error("this is a GPU run (about 1 GPU-h); pass --i-confirm-gpu to start it")

    import torch

    from jepa_mu.monitor.rebench import charged_rebench

    def device_check() -> None:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available")

    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    def start_sidecar() -> subprocess.Popen:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "jepa_mu.monitor.gpu_log",
                "--run-dir",
                str(a.out_dir),
                "--run-id",
                "p1-rebench",
                "--all-log",
                str(a.all_log),
            ]
        )

    # Always 3600 s with the frozen windows (minutes 0-5 and 40-60): D must not be tunable.
    result = charged_rebench(
        a.out_dir,
        a.budget,
        device=torch.device("cuda"),
        code_commit=commit,
        device_check=device_check,
        start_sidecar=start_sidecar,
    )
    if result["D"] is None:
        print(f"D could not be computed: {result['error']}", file=sys.stderr)
        return 1
    print(
        f"D = {result['D']:.4f}  (cold {result['cold_img_s']:.0f} -> late {result['late_img_s']:.0f} img/s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
