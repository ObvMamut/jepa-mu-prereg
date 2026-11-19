"""Generate the committed run configs, their manifests and the queues (05 §1.5; C G-14, D G-7).

    uv run --frozen python -I tools/gen_configs.py --phase p1a
    uv run --frozen python -I tools/gen_configs.py --phase p1b --tab-caps PATH
    uv run --frozen python -I tools/gen_configs.py --phase p1mb --retry RUN_ID:N [--retry ...]
    uv run --frozen python -I tools/gen_configs.py --phase p1c --alternate SLUG [--alternate ...]
    uv run --frozen python -I tools/gen_configs.py --phase p1c --alternate SLUG --tab-caps PATH
    uv run --frozen python -I tools/gen_configs.py --phase grid --g3 results/g3/g3.json
    uv run --frozen python -I tools/gen_configs.py --micro-batch-override CELL:ARM:N --amendment N
    uv run --frozen python -I tools/gen_configs.py --ladder-drop-hfix PHASE [...] --amendment N
    uv run --frozen python -I tools/gen_configs.py --ladder-drop-attentive PHASE [...] --amendment N
    uv run --frozen python -I tools/gen_configs.py --ladder-drop-anchor-b3 --amendment N

``grid`` (Task 23) is G3's grid, written all or nothing: ``results/cells.csv``, every P2-P6
config, the queues ``configs/queues/p{2..7}a.csv``, the manifests
``configs/runs/MANIFEST-p{2..6}.sha256`` (P7 has no config, so no manifest) and the amendment-1
draft under ``results/g3/amendment-1-draft/``. It never writes ``prereg/``
(``jepa_mu.runner.grid``). The draft pins ``RESULTS/g3/g3.json``, so ``--g3`` must hold exactly
that file's record; anything else is refused before the first write. ``--layers-root DIR`` reads the layers from DIR instead of
``configs`` (R22: the rehearsal's scratch datasets layer); ``--results-root DIR`` (default
``results``) is where cells.csv and the drafts go.

``--micro-batch-override`` (RD-C5) re-emits a whole (cell, arm) set at a lower micro-batch, and
the ladder modes carry out 05 section 5.6's items: ``--ladder-drop-hfix`` (C G-15, item 3) the
named phases' seed-0 P configs without the continuation, ``--ladder-drop-attentive`` (RD-C6,
item 2) their Arm P seed-0 finals with ``eval.attentive: false``, each skipping any run already
started under ``--runs-root`` (default ``runs``), and ``--ladder-drop-anchor-b3`` (RD-C6, item
1) takes the ``cifar100__b3`` anchor out of ``p6a.csv``, refused once any of its runs has
started. All change committed configs, so all need ``--amendment N`` above the configs' own and
every filed amendment; the old bytes go to ``configs/runs/superseded/amendment-N/``. All redraft
``results/amendment-N-draft/MANIFEST-v1.N.sha256.draft`` and print that PF05 refuses every queue
row until amendment N is filed and tagged. The override also prints the set's runs that already
have a run directory: retiring them (A09, ``runs/{id}`` to ``runs/{id}.failed.{n}``) before the
set re-runs is the executor's job.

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

from jepa_mu.analysis.g3 import read_g3
from jepa_mu.runner import budget, genset, grid, p1
from jepa_mu.runner.resolve import ConfigError, repo_path

P1_PHASES = ("p1a", "p1b", "p1mb", "p1c")
AMENDING = "--micro-batch-override or a --ladder-drop-* mode"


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


def _grid_modes(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a flag the mode does not take (exit 2), before anything is read or written."""
    grid_mode = args.phase == "grid"
    amending = args.ladder_drop_anchor_b3 or any(
        v is not None
        for v in (args.micro_batch_override, args.ladder_drop_hfix, args.ladder_drop_attentive)
    )
    if grid_mode and args.g3 is None:
        ap.error("--g3 PATH (results/g3/g3.json) is required with --phase grid")
    for flag, value in (("--g3", args.g3), ("--layers-root", args.layers_root)):
        if value is not None and not grid_mode:
            ap.error(f"{flag} is only allowed with --phase grid")
    if args.results_root is not None and not (grid_mode or amending):
        ap.error("--results-root is only allowed with --phase grid and the amendment modes")
    if amending and args.amendment is None:
        ap.error(
            "--amendment N is required: --micro-batch-override and the --ladder-drop-* modes "
            "change frozen configs, which only a new amendment may do (RD-C5, RD-C6, ruling 4)"
        )
    if args.amendment is not None and not amending:
        ap.error(f"--amendment N is only allowed with {AMENDING}")
    if args.runs_root is not None and not amending:
        ap.error(f"--runs-root is only allowed with {AMENDING}")
    if args.phase not in P1_PHASES and (args.tab_caps is not None or args.retry or args.alternate):
        ap.error("--tab-caps, --retry and --alternate are P1 flags (--phase p1*)")


def _p1_flags(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if (args.phase == "p1b") and args.tab_caps is None:
        ap.error("--tab-caps PATH is required with --phase p1b")
    if args.tab_caps is not None and args.phase not in ("p1b", "p1c"):
        ap.error("--tab-caps PATH is only allowed with --phase p1b or p1c")
    if (args.phase == "p1mb") != bool(args.retry):
        ap.error("--retry RUN_ID:N is required with --phase p1mb and only allowed there")
    if (args.phase == "p1c") != bool(args.alternate):
        ap.error("--alternate SLUG is required with --phase p1c and only allowed there")


def _p1_main(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.phase in ("p1mb", "p1c"):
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
    if args.phase == "p1a":
        g = p1.write_p1a(args.out)
    else:
        g = p1.write_p1b(p1.read_tab_caps(args.tab_caps), args.out)
    print(
        f"{args.phase}: {len(g.written)} files written, {len(g.unchanged)} unchanged "
        f"({len(g.configs)} run configs + 1 queue) under {args.out}; "
        f"{p1.MANIFEST_NAME} rewritten with {g.manifest_entries} entries"
    )
    return 0


def _grid_main(args: argparse.Namespace) -> int:
    results = Path("results") if args.results_root is None else args.results_root
    if args.phase == "grid":
        g3 = read_g3(repo_path(args.g3))
        grid.check_g3_json(g3, results)  # before any write: the draft pins results/g3/g3.json
        layers = Path("configs") if args.layers_root is None else args.layers_root
        written = grid.write_grid(g3, out_root=args.out, layers_root=layers, results_root=results)
        draft = grid.draft_amendment(
            g3,
            out_dir=repo_path(results) / grid.DRAFT_DIR,
            out_root=args.out,
            results_root=results,
        )
        print(
            f"grid: {g3.choice}, {len(written)} files written under {args.out} and {results}; "
            f"amendment-1 draft at {draft.parent} (approve it before filing it under prereg/)"
        )
        return 0
    runs = Path("runs") if args.runs_root is None else args.runs_root
    common = {"amendment": args.amendment, "out_root": args.out, "results_root": results}
    if args.micro_batch_override is not None:
        r = grid.micro_batch_override(args.micro_batch_override, runs_root=runs, **common)
        what = f"micro-batch override {args.micro_batch_override}"
        if r.started:
            started = (
                f"started runs of the re-emitted set: {' '.join(r.started)}. The executor "
                f"retires each before the set re-runs (A09): rename {runs}/{{id}} to "
                f"{runs}/{{id}}.failed.{{n}}. A done row is never relaunched, so a finished "
                "run at the old micro-batch would sit beside re-runs at the new one (RD-C5)"
            )
        else:
            started = "no run of the re-emitted set has a run directory"
    elif args.ladder_drop_hfix is not None:
        r = grid.drop_continuation(args.ladder_drop_hfix, runs_root=runs, **common)
        what = f"continuation dropped in {' '.join(args.ladder_drop_hfix)}"
        started = (
            f"started runs that keep their continuation: {' '.join(r.started)}"
            if r.started
            else "no continuing run had started"
        )
    elif args.ladder_drop_attentive is not None:
        phases = " ".join(args.ladder_drop_attentive)
        r = grid.drop_attentive(args.ladder_drop_attentive, runs_root=runs, **common)
        what = f"attentive deltas dropped in {phases}"
        started = (
            f"started runs that keep their attentive probe: {' '.join(r.started)}"
            if r.started
            else "no P seed-0 final with the attentive probe had started"
        )
        if not r.written:  # the controller's ruling: not a refusal, an empty re-emit
            started += (
                f"\nnothing was re-emitted: no unstarted P seed-0 final in {phases} still fits "
                "the attentive probe"
            )
    else:
        r = grid.drop_anchor_b3(runs_root=runs, **common)
        what = f"the {budget.ANCHOR_LADDER_CELL} anchor dropped"
        record = repo_path(args.out) / "runs" / genset.SUPERSEDED / f"amendment-{r.amendment}"
        started = (
            f"removed from p6a.csv: {' '.join(r.removed)}; their configs, the old queue and the "
            f"old MANIFEST-p6.sha256 are kept in {record}"
            if r.removed
            else f"nothing was re-emitted: the anchor is already dropped (its record: {record})"
        )
    print(f"amendment {r.amendment}, {what}: {len(r.written)} files written under {args.out}")
    print(started)
    print(f"draft prereg manifest: {r.draft}")
    print(r.pf05)
    print(r.filing)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/gen_configs.py", description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--phase", choices=(*P1_PHASES, "grid"))
    mode.add_argument("--micro-batch-override", metavar="CELL:ARM:N", help="RD-C5")
    mode.add_argument("--ladder-drop-hfix", nargs="+", metavar="PHASE", help="C G-15, item 3")
    mode.add_argument("--ladder-drop-attentive", nargs="+", metavar="PHASE", help="RD-C6, item 2")
    mode.add_argument("--ladder-drop-anchor-b3", action="store_true", help="RD-C6, item 1")
    ap.add_argument("--tab-caps", type=Path, metavar="PATH", help="p1b, p1c: tabular time-caps")
    ap.add_argument("--retry", action="append", default=[], metavar="RUN_ID:N", help="p1mb only")
    ap.add_argument("--alternate", action="append", default=[], metavar="SLUG", help="p1c only")
    ap.add_argument("--g3", type=Path, metavar="PATH", help="grid: results/g3/g3.json")
    ap.add_argument("--layers-root", type=Path, metavar="DIR", help="grid: the layers (R22)")
    ap.add_argument("--results-root", type=Path, metavar="DIR", help="grid, amendments")
    ap.add_argument("--amendment", type=int, metavar="N", help="the amendment modes")
    ap.add_argument("--runs-root", type=Path, metavar="DIR", help="the amendment modes")
    ap.add_argument("--out", type=Path, default=Path("configs"), metavar="DIR")
    args = ap.parse_args(argv)
    _grid_modes(ap, args)
    p1_mode = args.phase in P1_PHASES
    if p1_mode:
        _p1_flags(ap, args)
    try:
        return _p1_main(ap, args) if p1_mode else _grid_main(args)
    except p1.UsageRefusal as e:
        print(f"gen_configs: {e}", file=sys.stderr)
        return 2
    except (ConfigError, FileExistsError, ValueError, TypeError, OSError) as e:
        print(f"gen_configs: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
