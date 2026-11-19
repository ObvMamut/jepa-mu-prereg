"""Show or record the environment baseline that preflight check PF11 compares against.

    uv run --frozen python -I tools/env_baseline.py                 # show (read-only)
    uv run --frozen python -I tools/env_baseline.py --record        # write results/env_baseline.json
    uv run --frozen python -I tools/env_baseline.py --record --replace "<reason>"

Without flags it prints the current fingerprint fields, the fingerprint and how they compare
with the recorded baseline; it writes nothing.

``--record`` writes ``{fields, fingerprint, recorded_utc}``. It refuses to overwrite an existing
baseline unless ``--replace "<reason>"`` is given. A replacement is a cohort boundary (digest
06 D14): ledger it first, with the reason, and cite that entry in the reason text.

When: once, at P1 start, after the user's D14 decision (ruling R19), before the first P1 GPU
run. Not during Phase 2.

The logic lives in ``jepa_mu.runner.env``; this file only parses argv (06:222-224).
"""

import argparse
import json
import sys
from pathlib import Path

from jepa_mu.runner.env import (
    BASELINE_REL,
    changed_fields,
    env_fingerprint,
    fingerprint_fields,
    record_baseline,
)
from jepa_mu.utils.hashing import canonical_json

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", action="store_true", help="write the baseline file")
    ap.add_argument("--replace", metavar="REASON", help="with --record: replace an existing one")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / BASELINE_REL, help="baseline path")
    args = ap.parse_args(argv)
    if args.replace is not None and not args.record:
        ap.error("--replace needs --record")
    if args.replace is not None and not args.replace.strip():
        ap.error("--replace needs a non-empty reason")

    if args.record and args.out.exists() and args.replace is None:
        print(
            f"refusing: {args.out} exists. Replacing it starts a new cohort: ledger it, then "
            'rerun with --replace "<reason>".',
            file=sys.stderr,
        )
        return 1

    fields = fingerprint_fields(REPO_ROOT)
    if args.record:
        rec = record_baseline(args.out, fields, replace_reason=args.replace)
        print(f"recorded {args.out}: fingerprint {rec['fingerprint']} at {rec['recorded_utc']}")
        return 0

    print(canonical_json(fields), end="")
    print(f"fingerprint {env_fingerprint(fields)}")
    if not args.out.is_file():
        print(f"no baseline at {args.out}")
        return 0
    base = json.loads(args.out.read_text(encoding="utf-8"))
    if base.get("fingerprint") == env_fingerprint(fields):
        print(f"matches the baseline recorded {base.get('recorded_utc')}")
    else:
        changed = ", ".join(changed_fields(base.get("fields") or {}, fields))
        print(f"DIFFERS from baseline {base.get('fingerprint')} (changed: {changed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
