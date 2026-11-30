"""Write the paper's figures as tidy CSVs plus pgfplots snippets (docs/paper/figures.md).

    uv run --frozen python -I tools/figures.py --in DIR --out DIR [--root ROOT]

* ``--in``: the folder holding the scorecard's exports, ``grid.csv``, ``benefit.csv`` and
  ``predictors.csv`` (``python -I -m jepa_mu.analysis.scorecard`` writes them into
  ``results/`` at P7).
* ``--out``: where the figures go, one ``.csv`` per table and one ``.tex`` per figure, plus
  ``figures-preview.tex`` (one page per figure). It must not be ``--in``, and it must hold no file
  this run would not write.
* ``--root``: also draw the verdict layers (F3's summary panel, F4's notes, F5's strip, F6, F7,
  F8's smoke panel and anchor CIs). The verdicts are evaluated from ``ROOT`` exactly as the
  scorecard evaluates them (``scorecard.load_inputs`` + ``evaluate``, the frozen streams, so the
  numbers are the scorecard's). Before that, the exports are regenerated from ``ROOT`` into a
  temporary folder and must be byte-identical to ``--in``'s, so the marks and the verdicts come
  from one grid. The smoke pair's snapshots are read from ``ROOT/runs``. This runs every
  bootstrap again: minutes of CPU, no GPU.

The filed H2 classes F4 needs come from the frozen ``prereg/predictions-v1.csv`` (sha256-checked
by ``frozen.load_predictions``).

Exit 1: an input is missing or refused, with the reason; 2: a usage error. Thin entrypoint
(06:222-224): the figures are ``jepa_mu.analysis.figures``'.
"""

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.analysis import figures, frozen, p1, scorecard
from jepa_mu.runner.p1 import SMOKE_RUN_IDS, SMOKE_SUFFIXES


def _verdict_layers(root: Path, in_dir: Path):
    """The scorecard's verdicts and the smoke pair's snapshots, from ``root``; refuses exports in
    ``in_dir`` that are not the ones ``root`` regenerates."""
    results = root / "results"
    inputs = scorecard.load_inputs(
        results_csv=results / "results.csv",
        cells_csv=results / "cells.csv",
        runs_root=root / "runs",
        configs=root / "configs",
    )
    with tempfile.TemporaryDirectory(prefix="jepa-figures-") as tmp:
        scorecard.exports(inputs, Path(tmp))
        for name in scorecard.EXPORTS:
            if (Path(tmp) / name).read_bytes() != (in_dir / name).read_bytes():
                raise ValueError(
                    f"{in_dir / name} is not the {name} that {root} regenerates: re-run the "
                    "scorecard so the marks and the verdicts come from one grid"
                )
    verdicts = scorecard.evaluate(inputs)
    smoke = {}
    for suffix, run_id in zip(SMOKE_SUFFIXES, SMOKE_RUN_IDS, strict=True):
        path = root / "runs" / run_id / scorecard.MEDIATORS
        snaps = p1.read_snapshots(path)
        if not snaps:
            raise ValueError(f"{path}: no snapshots for the smoke pair's -{suffix} run")
        smoke[suffix] = snaps
    return verdicts, smoke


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
        ex = figures.read_exports(args.in_dir)
        verdicts = smoke = None
        if args.root is not None:
            verdicts, smoke = _verdict_layers(args.root, args.in_dir)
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
