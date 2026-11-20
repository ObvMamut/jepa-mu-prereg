"""Start a run queue by hand, under a sleep inhibitor (06 §8.2; digest 06 §1.7, D08; ruling R18).

    uv run --frozen python -I tools/runqueue.py --queue configs/queues/p1a.csv --lid inhibit

``--lid`` is required, because it is the user's D08 choice and there is no safe default:

* ``inhibit``: lid close is ignored while the queue runs. On this laptop elogind has
  ``LidSwitchIgnoreInhibited=yes``, so a plain ``sleep`` inhibitor does *not* stop a lid-close
  suspend; only ``handle-lid-switch`` does. Each suspend kills the CUDA context and costs up to
  one checkpoint interval of work.
* ``allow``: a lid close suspends; the queue resumes the run after the wake (a suspend is never
  counted as an attempt, D07).

The tool re-executes itself as ``elogind-inhibit --what=sleep:idle[:handle-lid-switch]
--who=jepa-mu --why="jepa-mu grid" --mode=block <this command>`` (``systemd-inhibit`` with the
same flags if that is what exists; neither -> refuse to start). The inhibitor lives exactly as
long as the queue process, and the queue exits when nothing runnable is left. ``JEPA_MU_INHIBITED=1``
marks the re-executed process. ``zzz``/``ZZZ`` write ``/sys/power/state`` directly and cannot be
inhibited: do not use them while a queue runs.

``--device``, ``--runs-root`` and ``--data-root`` are passed to every training child (the Task 15
CPU rehearsal uses ``--device cpu``); ``--budget`` is the GPU-hour ledger. A CPU run's meter
counts CPU seconds, and the ledger has no device column, so ``--device cpu`` is refused (exit 2)
while ``--budget`` is the real ledger, ``results/budget.csv`` (the default): pass a scratch
``--budget`` for a rehearsal. ``--root DIR`` (R21) holds the ``configs/`` and ``results/`` that
every child, CPU row and stage reads and writes (default: the repository, with no ``--root``
passed on). A CPU queue must not write the real ``results/`` or ``configs/derived/``, so
``--device cpu`` is also refused (exit 2) unless ``--root`` names a scratch tree. See
``jepa_mu.runner.queue`` for what the queue does.

Resuming after a post-run halt. A row whose training ended done can still halt the queue after
it: the throughput check (cause ``throughput``, its run mean below 75 % of G3's reference, or a
check that could not answer), or a failed evaluation action (cause ``re_eval``, ``commit_staged``
or ``gc``; the CPU stage's output is in ``runs/<run_id>/stage.log``). The row's ``status.json``
says why in ``blocked_reason``, and the throughput verdict is on its last ``history`` entry. Such
a row is never retrained. To resume, run this same command again. The restart is the go-ahead:
the row goes back to ``done`` (a ``note`` event with ``what=unblocked``), and only what was left
after its training runs. **Any restart counts as the go-ahead, a reboot recovery included.** A
throughput halt is therefore overridden simply by restarting, because its verdict is recorded on
the attempt and never asked again. Anything to change about the row (retiring its run directory,
editing the queue file) must happen before that restart.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INHIBITED_ENV = "JEPA_MU_INHIBITED"
INHIBITORS = ("elogind-inhibit", "systemd-inhibit")
REAL_LEDGER = Path("results/budget.csv")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--queue", type=Path, required=True, help="queue file (configs/queues/*.csv)")
    ap.add_argument(
        "--lid",
        choices=("inhibit", "allow"),
        required=True,
        help="lid close while the queue runs: inhibit (ignored) or allow (suspends)",
    )
    ap.add_argument("--device", choices=("cuda", "cpu"), default=None)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--budget", type=Path, default=REAL_LEDGER)
    ap.add_argument("--root", type=Path, default=None,
                    help="holds configs/ and results/ (default: the repository; R21)")  # fmt: skip
    return ap.parse_args(list(argv))


def _same_file(a: Path, b: Path) -> bool:
    """Whether two paths name the same file (``..`` and symlinks resolved; nothing need exist)."""
    return a.resolve() == b.resolve()


def inhibit_argv(
    lid: str, argv: Sequence[str], *, which: Callable[[str], str | None] = shutil.which
) -> list[str] | None:
    """The re-exec command, or ``None`` when no inhibitor is installed."""
    tool = next((path for name in INHIBITORS if (path := which(name))), None)
    if tool is None:
        return None
    what = "sleep:idle:handle-lid-switch" if lid == "inhibit" else "sleep:idle"
    return [
        tool, f"--what={what}", "--who=jepa-mu", "--why=jepa-mu grid", "--mode=block",
        sys.executable, "-I", str(Path(__file__).resolve()), *argv,
    ]  # fmt: skip


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    execvpe: Callable[[str, list[str], dict[str, str]], object] = os.execvpe,
    run: Callable[..., int] | None = None,
    prefix: str | None = None,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)  # a missing --lid is an argparse error: exit 2
    venv = REPO_ROOT / ".venv"
    prefix = sys.prefix if prefix is None else prefix
    if Path(prefix).resolve() != venv.resolve():
        # The CPU stage runs this interpreter (queue.stage_command, review M8), so a queue
        # started outside the repo venv would evaluate with other packages; PF06 only checks
        # the preflight's and the train child's interpreters (final re-review N1).
        print(
            f"refusing to run the queue under {prefix}: start it in the repo venv {venv} "
            "(uv run --frozen --offline --no-sync python tools/runqueue.py ...), which the CPU "
            "stage inherits.",
            file=sys.stderr,
        )
        return 2
    if args.device == "cpu" and _same_file(REPO_ROOT / args.budget, REPO_ROOT / REAL_LEDGER):
        print(
            "refusing --device cpu with the real ledger results/budget.csv: a CPU run's meter "
            "counts CPU seconds, and they must never enter the GPU-hour ledger. Pass a scratch "
            "--budget (e.g. --budget /tmp/scratch-budget.csv).",
            file=sys.stderr,
        )
        return 2
    if args.device == "cpu" and (args.root is None or _same_file(REPO_ROOT / args.root, REPO_ROOT)):
        print(
            "refusing --device cpu with the repository as --root: a CPU queue must never append "
            "to the real results/results.csv or write configs/derived/. Pass a scratch --root "
            "(e.g. --root /tmp/scratch-root, holding configs/ and results/).",
            file=sys.stderr,
        )
        return 2
    if args.device == "cuda" and args.root is not None:
        print(
            "refusing --root with --device cuda: --root is the CPU rehearsal's (R21, R22), and "
            "runner.run refuses it on CUDA (exit 2), so every train row would block; run the GPU "
            "queue without --root.",
            file=sys.stderr,
        )
        return 2
    environ = os.environ if environ is None else environ
    if environ.get(INHIBITED_ENV) != "1":
        cmd = inhibit_argv(args.lid, argv, which=which)
        if cmd is None:
            print(
                f"neither of {', '.join(INHIBITORS)} is on PATH: refusing to start a queue that "
                "the laptop could suspend under (R18, D08)",
                file=sys.stderr,
            )
            return 1
        print(f"re-exec under {' '.join(cmd[:5])}", flush=True)
        execvpe(cmd[0], cmd, {**environ, INHIBITED_ENV: "1"})
        return 0  # reached only when execvpe is a test double

    from jepa_mu.runner.queue import run_default

    print(f"lid policy: {args.lid}; inhibitor held by the parent process", flush=True)
    return (run or run_default)(
        args.queue,
        repo_root=REPO_ROOT,
        device=args.device,
        runs_root=args.runs_root,
        data_root=args.data_root,
        budget_path=args.budget,
        results_root=args.root,
    )


if __name__ == "__main__":
    raise SystemExit(main())
