"""Phase smoke test: about 50 steps of every model shape of a phase, through the real run entrypoint
and the real preflight, with one kill/resume cycle per shape (06:533-540; ``runner.smoke``).

It is the first GPU contact after the user's review and the prerequisite of the phase: "a phase
may not start until its smoke test passed on the exact commit that will run it". It trains under
``runs/smoke/{phase}-{commit12}/`` and writes ``results/smoke/{phase}.json``. On CUDA it uses the
GPU (each P1 shape: two short child processes plus one feature pass), so it refuses to start
without ``--i-confirm-gpu`` (ruling R1). On CUDA it then runs the GPU variant of the
resume-determinism test (``pytest -m gpu tests/train/test_train_resume.py``, digest 06 D13), and
the smoke passes only if that passes too::

    uv run --frozen --offline python -I tools/smoke.py --phase p1 --i-confirm-gpu

Every child goes through the real preflight PF01-PF11. Before ``results/env_baseline.json`` is
recorded (``tools/env_baseline.py``, ruling R19), PF11 refuses every child, on CUDA and on the
CPU alike, and the smoke stops at its first shape with that refusal: that is correct, not a bug.
``--device cpu`` exists for a CPU rehearsal once a baseline exists; this tool has no way past
the preflight (the CPU test in tests/runner/test_runner_smoke.py uses a test-only seam).

Exit status: 0 the smoke passed, 1 it ran and failed (the JSON names every failed shape),
2 usage or a refusal before anything was launched.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CUBLAS_WORKSPACE_CONFIG = ":4096:8"  # must be in the environment before torch initializes CUDA
PHASES = ("p1",)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Before results/env_baseline.json exists, the real preflight refuses every child "
        "(PF11: no baseline), on CUDA and on the CPU: the smoke then stops at its first shape "
        "with that refusal, which is correct. Record the baseline first (tools/env_baseline.py).",
    )
    ap.add_argument("--phase", choices=PHASES, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--steps", type=int, default=50, help="training steps per shape (1..200)")
    ap.add_argument(
        "--i-confirm-gpu",
        action="store_true",
        help="required with --device cuda: acknowledges that this uses the GPU",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.device == "cuda" and not a.i_confirm_gpu:
        ap.error("the smoke trains on the GPU; pass --i-confirm-gpu to start it")
    # Before torch is imported (a no-op for the variables when it already is, as in tests). No
    # CUDA query here: this process must hold no CUDA context while a child preflights (PF10).
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    from jepa_mu.runner.smoke import SmokeRefused, run_smoke
    from jepa_mu.utils.seeding import apply_process_flags

    apply_process_flags()  # TF32 off (feature extraction refuses without it), deterministic kernels
    try:
        result = run_smoke(a.phase, device=torch.device(a.device), steps=a.steps)
    except SmokeRefused as e:
        print(f"smoke: refused: {e}", file=sys.stderr)
        return 2
    for r in result["shapes"]:
        verdict = "ok" if not r["errors"] else "FAIL: " + "; ".join(r["errors"])
        peak = r["peak_vram_bytes"]
        vram = f"{peak / 2**30:.2f} GiB" if peak is not None else "-"
        print(f"{r['pool_slug']:>12} {r['backbone']} {r['arm']:<4} {r['base_run_id']:<34} "
              f"train {r['train_wall_s'] or 0:7.1f} s  probe {r['probe_s'] or 0:5.1f} s  "
              f"VRAM {vram:>9}  {verdict}")  # fmt: skip
    det = result["determinism_gpu"]
    if det is not None:
        verdict = "ok" if det["passed"] else "FAIL: " + "; ".join(det["errors"])
        print(f"GPU resume determinism (pytest -m gpu): {det['wall_s'] or 0:.1f} s, "
              f"{det['determinism_warnings']} determinism warnings  {verdict}")  # fmt: skip
    print(f"smoke {a.phase} on {a.device} at {result['commit'][:12]}: "
          f"{'PASS' if result['pass'] else 'FAIL'}")  # fmt: skip
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
