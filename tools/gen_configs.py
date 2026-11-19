"""Generate the committed P1 run configs, their manifest and the queues (05 §1.5; C G-14, D G-7).

    uv run --frozen python -I tools/gen_configs.py --phase p1a
    uv run --frozen python -I tools/gen_configs.py --phase p1b --tab-caps PATH
    uv run --frozen python -I tools/gen_configs.py --phase p1mb --retry RUN_ID:N [--retry ...]
    uv run --frozen python -I tools/gen_configs.py --phase p1c --alternate SLUG [--alternate ...]
    uv run --frozen python -I tools/gen_configs.py --phase p1c --alternate SLUG --tab-caps PATH

``p1a`` writes the 51 run configs (smoke pair, timing, shape pass, R16 shape run) and
``configs/queues/p1a.csv``. ``p1b`` writes the 8 Arm S plateau pilots and ``configs/queues/p1b.csv``
once the tabular time-caps exist; ``PATH`` is a JSON object ``{"adult": E, "helena": E,
"jannis": E}`` in epochs.

``p1mb`` is the micro-batch fallback after an OOM at 256 (N is 128 or 64): per retry it writes
``RUN_ID-mbN`` (the base config at that micro-batch), a row of ``configs/queues/p1mb.csv`` and the
list ``configs/p1-mb-retries.json``. ``p1c`` is the full P1 treatment of a swapped-in alternate
(RD-D7), in two steps like p1a/p1b: without ``--tab-caps`` its timing run and 5 shape runs, with
``--tab-caps`` (``{"slug": E}`` for each tabular alternate, ``{}`` for none) its S pilot; both go to
``configs/queues/p1c.csv``.

Every phase rewrites ``configs/runs/MANIFEST-p1.sha256`` (``p1mb`` and ``p1c`` only append lines)
and refuses to overwrite an existing file whose bytes differ. Exit 1 is such a refusal, exit 2 a
bad argument (an unusable retry or alternate, or a flag the phase does not take). Thin entrypoint
(06:222-224): the logic is in ``jepa_mu.runner.p1`` and ``jepa_mu.runner.genset``. ``--out``
(default ``configs``; relative paths resolve against the repository root) only changes where files
are written; the layers are always read from ``configs/``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.runner import genset, p1
from jepa_mu.runner.resolve import ConfigError, repo_path


def _retries(ap: argparse.ArgumentParser, specs: Sequence[str]) -> dict[str, int]:
    retries: dict[str, int] = {}
    for spec in specs:
        run_id, sep, n = spec.rpartition(":")
        if not (sep and run_id and n.isdecimal()):
            ap.error(f"--retry {spec!r}: want RUN_ID:N with N a micro-batch (128 or 64)")
        if run_id in retries:
            ap.error(f"--retry names {run_id} twice")
        retries[run_id] = int(n)
    return retries


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/gen_configs.py", description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("p1a", "p1b", "p1mb", "p1c"), required=True)
    ap.add_argument("--tab-caps", type=Path, metavar="PATH", help="p1b, p1c: tabular time-caps")
    ap.add_argument("--retry", action="append", default=[], metavar="RUN_ID:N", help="p1mb only")
    ap.add_argument("--alternate", action="append", default=[], metavar="SLUG", help="p1c only")
    ap.add_argument("--out", type=Path, default=Path("configs"), metavar="DIR")
    args = ap.parse_args(argv)
    if (args.phase == "p1b") and args.tab_caps is None:
        ap.error("--tab-caps PATH is required with --phase p1b")
    if args.tab_caps is not None and args.phase not in ("p1b", "p1c"):
        ap.error("--tab-caps PATH is only allowed with --phase p1b or p1c")
    if (args.phase == "p1mb") != bool(args.retry):
        ap.error("--retry RUN_ID:N is required with --phase p1mb and only allowed there")
    if (args.phase == "p1c") != bool(args.alternate):
        ap.error("--alternate SLUG is required with --phase p1c and only allowed there")
    try:
        if args.phase == "p1a":
            g = p1.write_p1a(args.out)
        elif args.phase == "p1b":
            g = p1.write_p1b(p1.read_tab_caps(args.tab_caps), args.out)
        else:
            if args.phase == "p1mb":
                written = p1.write_p1mb(_retries(ap, args.retry), out_root=args.out)
            else:
                caps = None if args.tab_caps is None else p1.read_tab_caps(args.tab_caps)
                written = p1.write_p1c(args.alternate, out_root=args.out, tab_caps=caps)
            n = len(genset.read_manifest(repo_path(args.out) / "runs" / p1.MANIFEST_NAME))
            print(
                f"{args.phase}: {len(written)} files written under {args.out}; "
                f"{p1.MANIFEST_NAME} now has {n} entries"
            )
            return 0
    except p1.UsageRefusal as e:
        print(f"gen_configs: {e}", file=sys.stderr)
        return 2
    except (ConfigError, FileExistsError, ValueError, TypeError, OSError) as e:
        print(f"gen_configs: {e}", file=sys.stderr)
        return 1
    print(
        f"{args.phase}: {len(g.written)} files written, {len(g.unchanged)} unchanged "
        f"({len(g.configs)} run configs + 1 queue) under {args.out}; "
        f"{p1.MANIFEST_NAME} rewritten with {g.manifest_entries} entries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
