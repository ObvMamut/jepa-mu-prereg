"""Print one line per queue row: state, attempts, epoch, last-beat age, img/s (ruling R2: this
table is the human window into a running queue; there is no TensorBoard).

    uv run --frozen python -I tools/status.py --queue configs/queues/p1a.csv

Read-only: it reads each run's ``status.json`` and the tail of its ``train_log.csv`` and never
writes (``status.json`` has exactly one writer at a time, and this tool is never it). A relative
``--runs-root`` means the same directory as it does to ``tools/runqueue.py``: it is resolved
against the repository root, not the current directory.
"""

import argparse
from pathlib import Path

from jepa_mu.runner.queue import read_queue, repo_path, status_lines

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = ap.parse_args(argv)
    for line in status_lines(read_queue(args.queue), repo_path(args.runs_root, REPO_ROOT)):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
