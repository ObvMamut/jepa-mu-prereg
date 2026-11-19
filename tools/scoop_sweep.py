"""Run the scoop sweep: review 1's q1-q8 and the 2610.02344 version check against the arXiv API
(plan Task 24; digest D G-17; 05:934-938 (G4), 05:1160-1161 (the weekly scoop watch)).

    uv run --frozen python -I tools/scoop_sweep.py [--root DIR]

Network, by hand only: 9 GET requests to the free, keyless arXiv Atom API
(``export.arxiv.org/api/query``), 3 s apart, with a generic User-Agent and nothing about the user
in any request. The raw XML, its sha256 and ``sweep.json`` go under
``ROOT/results/scoop/{UTC date}/``, written once (a second sweep on the same date is refused).
It prints the counts and the new hits; ``tools/gate_block.py g4`` renders the ledger block. The
ruling (scoop or clean) is the user's, on the executor's relevance paragraphs.

Exit 1: a request failed or a response was refused (incomplete, truncated, an API error); nothing
is published under the date then. Thin entrypoint (06:222-224): ``jepa_mu.analysis.scoop``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.analysis import scoop
from jepa_mu.monitor.weekly import SCOOP
from jepa_mu.runner.resolve import REPO_ROOT


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="holds results/")
    args = ap.parse_args(argv)
    try:
        s = scoop.sweep(args.root / SCOOP, fetch=scoop.http_fetch)
    except (ValueError, OSError) as e:  # urllib's errors are OSErrors
        print(f"scoop_sweep: refused: {e}", file=sys.stderr)
        return 1
    print(f"sweep {s.date.isoformat()} -> {s.out_dir}")
    for q in s.queries:
        print(f"  {q['id']}  {s.counts[q['id']]:>4}  {q['search_query']}")
    print(f"  {scoop.WATCHED_ID}: v{s.watched_version}")
    print(f"  {len(s.new)} new hit(s):")
    for h in s.new:
        print(f"    arXiv:{h.arxiv_id}v{h.version}  {h.submitted.isoformat()}  {h.title}")
    print("render the ledger block with: tools/gate_block.py g4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
