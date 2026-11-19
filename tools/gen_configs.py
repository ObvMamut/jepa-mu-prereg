"""Generate the committed P1 run configs, their manifest and the queue (05 §1.5).

    uv run --frozen python -I tools/gen_configs.py --phase p1a
    uv run --frozen python -I tools/gen_configs.py --phase p1b --tab-caps PATH

``p1a`` writes the 51 run configs (smoke pair, timing, shape pass, R16 shape run) and
``configs/queues/p1a.csv``. ``p1b`` writes the 8 Arm S plateau pilots and ``configs/queues/p1b.csv``
once the tabular time-caps exist; ``PATH`` is a JSON object ``{"adult": E, "helena": E,
"jannis": E}`` in epochs. Both rewrite ``configs/runs/MANIFEST-p1.sha256`` and refuse to overwrite
an existing file whose bytes differ. Thin entrypoint (06:222-224): the logic is in
``jepa_mu.runner.p1``. ``--out`` (default ``configs``; relative paths resolve against the
repository root) only changes where files are written; the layers are always read from
``configs/``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.runner import p1
from jepa_mu.runner.resolve import ConfigError


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/gen_configs.py", description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("p1a", "p1b"), required=True)
    ap.add_argument("--tab-caps", type=Path, metavar="PATH", help="p1b only: tabular time-caps")
    ap.add_argument("--out", type=Path, default=Path("configs"), metavar="DIR")
    args = ap.parse_args(argv)
    if (args.phase == "p1b") != (args.tab_caps is not None):
        ap.error("--tab-caps PATH is required with --phase p1b and only allowed there")
    try:
        if args.phase == "p1a":
            written = p1.write_p1a(args.out)
        else:
            written = p1.write_p1b(p1.read_tab_caps(args.tab_caps), args.out)
    except (ConfigError, FileExistsError, ValueError, TypeError, OSError) as e:
        print(f"gen_configs: {e}", file=sys.stderr)
        return 1
    print(
        f"{args.phase}: {len(written)} run configs, queue and {p1.MANIFEST_NAME} under {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
