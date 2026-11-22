"""SDPA bitwise check: is attention forward+backward bitwise reproducible at every model shape of
the given grid phases? (06 §7.2; Task X100; ``jepa_mu.runner.sdpa_check``.)

The phase smoke runs this check itself, once per CUDA smoke, for the phase's shapes
(``results/smoke/{phase}.json`` key ``sdpa_bitwise``). This tool is for running it by hand::

    uv run --frozen --offline --no-sync python -I -B tools/sdpa_bitwise.py \\
        --device cuda --phase p5 --out /path/result.json --i-confirm-gpu

On CUDA it uses the GPU, so it refuses to start without ``--i-confirm-gpu`` (as ``tools/smoke.py``
does, ruling R1): never start it beside a live queue, whose next child's preflight (PF10) would
find the GPU busy. ``--device cpu`` checks the plumbing only (torch runs a different attention
kernel on the CPU). ``-B`` and the line below keep it from writing bytecode into ``src/``.

The logic lives in ``jepa_mu.runner.sdpa_check``; this file only parses argv (06:302-304).
Exit status: 0 every shape bitwise ok, 1 a shape differs, 2 usage or any error.
"""

import sys

sys.dont_write_bytecode = True  # before the package is imported: no __pycache__ under src/

from jepa_mu.runner import sdpa_check  # imports no torch


def main(argv: list[str] | None = None) -> int:
    ap = sdpa_check.parser()
    ap.description = __doc__.split("\n\n")[0]
    ap.add_argument(
        "--i-confirm-gpu",
        action="store_true",
        help="required with --device cuda: acknowledges that this uses the GPU",
    )
    args = sdpa_check.parse_args(argv, ap)
    if args.device == "cuda" and not args.i_confirm_gpu:
        ap.error("the check runs on the GPU; pass --i-confirm-gpu to start it")
    return sdpa_check.run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
