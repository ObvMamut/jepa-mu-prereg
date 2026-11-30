"""Write the paper's figures as tidy CSVs plus pgfplots snippets (docs/paper/figures.md).

    uv run --frozen python -I tools/figures.py --in DIR --out DIR [--root ROOT]

* ``--in``: the folder holding the scorecard's exports, ``grid.csv``, ``benefit.csv`` and
  ``predictors.csv`` (``python -I -m jepa_mu.analysis.scorecard`` writes them into
  ``results/`` at P7).
* ``--out``: where the figures go, one ``.csv`` per table and one ``.tex`` per figure, plus
  ``figures-preview.tex`` (one page per figure). It must not be ``--in``, and it must hold no file
  this run would not write.
* ``--root``: also draw the verdict layers (F3's summary panel, F4's notes, F5's strip, F6, F7,
  F8's smoke panel and anchor CIs), via ``figures.verdict_layers``: the verdicts are evaluated
  from ``ROOT`` exactly as the scorecard evaluates them, the exports ``ROOT`` regenerates must be
  byte-identical to the ones read from ``--in`` (read once; the figures are drawn from those same
  bytes), and the report the verdicts render must be byte-identical to the committed
  ``ROOT/results/scorecard.md``. The smoke pair's snapshots are read from ``ROOT/runs``; a
  missing smoke log refuses the whole ``--root`` run. This runs every bootstrap again: CPU only.

The filed H2 classes F4 needs come from the frozen ``prereg/predictions-v1.csv`` (sha256-checked
by ``frozen.load_predictions``).

Exit 1: an input is missing or refused, with the reason; 2: a usage error. Thin entrypoint
(06:222-224): the figures are ``jepa_mu.analysis.figures``'.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.analysis import figures, frozen


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="in_dir", type=Path, required=True, help="the exports' folder")
    ap.add_argument("--out", type=Path, required=True, help="the figures' folder")
    ap.add_argument("--root", type=Path, default=None, help="evaluate the verdict layers here")
    args = ap.parse_args(argv)
    if args.out.resolve() == args.in_dir.resolve():
        print("figures: --out must not be --in (the exports' folder)", file=sys.stderr)
        return 2
    try:
        ex = figures.read_exports(args.in_dir)  # the one read: marks and checks use these bytes
        verdicts = smoke = None
        if args.root is not None:
            verdicts = figures.verdict_layers(args.root, ex)
            smoke = figures.smoke_logs(args.root)
        figs = figures.build(
            ex, predictions=frozen.load_predictions(), verdicts=verdicts, smoke=smoke
        )
        paths = figures.write(figs, args.out)
    except (ValueError, OSError) as e:
        print(f"figures: refused: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
