"""Phase smoke test: about 50 steps of every model shape of a phase, through the real run entrypoint
and the real preflight, with one kill/resume cycle per shape (06:587-594; ``runner.smoke``).

It is the first GPU contact after the user's review and the prerequisite of the phase: "a phase
may not start until its smoke test passed on the exact commit that will run it". It trains under
``runs/smoke/{phase}-{commit12}/`` and writes ``results/smoke/{phase}.json``. On CUDA it uses the
GPU (each P1 shape: two short child processes plus one feature pass), so it refuses to start
without ``--i-confirm-gpu`` (ruling R1). On CUDA it then runs the GPU variant of the
resume-determinism test (``pytest -m gpu tests/train/test_train_resume.py``, digest 06 D13) and
the SDPA bitwise check of the phase's shapes (``runner.sdpa_check``, 06 §7.2), and the smoke
passes only if both pass too::

    uv run --frozen --offline python -I tools/smoke.py --phase p5 --i-confirm-gpu

That check measures the grid phases' shapes only (P2-P6), so a CUDA smoke of P1 is refused
before anything starts (exit 2): P1 is complete (G3 passed), and nothing could clear its pilot
shapes' attention-kernel messages. ``--phase p1 --device cpu``, the CPU rehearsal, still runs.

Every child goes through the real preflight PF01-PF11, and before it creates anything the smoke
runs that preflight once for its first shape (``runner.run <run> --preflight-only``). Before
``results/env_baseline.json`` is recorded (``tools/env_baseline.py``, ruling R19) PF11 refuses,
on CUDA and on the CPU alike: the smoke prints the preflight's lines and exits 3 having created
nothing, so recording the baseline and running again is all it takes. That is correct, not a
bug. ``--device cpu`` exists for a CPU rehearsal once a baseline exists; this tool has no way
past the preflight (the CPU test in tests/runner/test_runner_smoke.py uses a test-only seam).

This process never imports torch (a CUDA context here would make every child's GPU-idle check,
PF10, refuse); the feature pass runs in its own short-lived child (``runner.smoke``). Ctrl-C
stops the running child's whole process group and writes the partial result (``pass`` false).

Exit status: 0 the smoke passed, 1 it ran and failed (the JSON names every failed shape; a
shape fails on any determinism warning other than the fused attention kernel's, and on that one
unless the SDPA bitwise check found the shape reproducible), 2 usage or a refusal before
anything was launched,
3 the preflight refused (nothing created), 4 the preflight crashed or timed out (nothing created;
its output is printed, read that first).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHASES = ("p1", "p2", "p3", "p4", "p5", "p6")
"""Every phase that trains: P1 and the grid's P2-P6, each smoked before it starts (06:739-740).
P7 trains nothing (one bench row, the re-evaluation), so it has no shape to smoke."""
EXIT_PREFLIGHT_REFUSED = 3
EXIT_PREFLIGHT_CRASHED = 4


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Before creating anything, the smoke runs the real preflight once for its first "
        "shape (runner.run <run> --preflight-only). Before results/env_baseline.json exists it "
        "refuses (PF11: no baseline), on CUDA and on the CPU: the smoke prints its lines and "
        "exits 3 having created nothing, which is correct. Record the baseline "
        "(tools/env_baseline.py), then run the smoke again. A preflight that crashes or times "
        "out is not a refusal: its output is printed and the exit status is 4. Exit status: "
        "0 passed, 1 ran and failed, 2 usage or refusal, 3 preflight refused, 4 preflight "
        "crashed.",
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
    # No torch here, not even an import (it imports torch.cuda): this process must hold no CUDA
    # context while a child preflights (PF10). Every child gets the queue's own environment.
    from jepa_mu.runner.smoke import (
        SmokePreflightCrashed,
        SmokePreflightRefused,
        SmokeRefused,
        determinism_summary,
        run_smoke,
    )

    try:
        result = run_smoke(a.phase, device=a.device, steps=a.steps)
    except SmokePreflightRefused as e:
        print(f"smoke: refused by the preflight: {e}", file=sys.stderr)
        return EXIT_PREFLIGHT_REFUSED
    except SmokePreflightCrashed as e:
        print(f"smoke: the preflight crashed (not a refusal): {e}", file=sys.stderr)
        return EXIT_PREFLIGHT_CRASHED
    except SmokeRefused as e:
        print(f"smoke: refused: {e}", file=sys.stderr)
        return 2
    for r in result["shapes"]:
        verdict = "ok" if not r["errors"] else "FAIL: " + "; ".join(r["errors"])
        peak = r["peak_vram_bytes"]
        vram = f"{peak / 2**30:.2f} GiB" if peak is not None else "-"
        print(f"{r['pool_slug']:>12} {r['backbone']} {r['arm']:<4} {r['base_run_id']:<34} "
              f"train {r['train_wall_s'] or 0:7.1f} s  probe {r['probe_s'] or 0:5.1f} s  "
              f"VRAM {vram:>9}  "
              f"determinism_warnings={determinism_summary(r.get('determinism_warnings'))}  "
              f"{verdict}")  # fmt: skip
    det = result["determinism_gpu"]
    if det is not None:
        verdict = "ok" if det["passed"] else "FAIL: " + "; ".join(det["errors"])
        kinds = det.get("determinism_warning_kinds") or {}
        classes = ", ".join(f"{k} {n}" for k, n in kinds.items())
        print(f"GPU resume determinism (pytest -m gpu): {det['wall_s'] or 0:.1f} s, "
              f"{det['determinism_warnings']} determinism warnings ({classes or '-'})  "
              f"{verdict}")  # fmt: skip
    sdpa = result.get("sdpa_bitwise")  # absent from a result written before the check
    if sdpa is not None:
        bad = [*sdpa["errors"], *([f"not bitwise reproducible: {', '.join(sdpa['not_ok'])}"]
                                  if sdpa["not_ok"] else [])]  # fmt: skip
        verdict = "ok" if sdpa["passed"] else "FAIL: " + "; ".join(bad)
        ran = sum(s["status"] == "ran" for s in sdpa["shapes"])
        print(f"SDPA bitwise check (runner.sdpa_check): {sdpa['wall_s'] or 0:.1f} s, "
              f"{ran} of {len(sdpa['shapes'])} shapes ran  {verdict}")  # fmt: skip
    print(f"smoke {a.phase} on {a.device} at {result['commit'][:12]}: "
          f"{'PASS' if result['pass'] else 'FAIL'}")  # fmt: skip
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
