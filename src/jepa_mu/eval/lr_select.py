"""The probe LR rule on its own, in pure Python (prereg §10.2; digest 04 G12; plan Task 5 R-T5a).

``select_lr`` is the rule ``eval.linear_probe.run_protocol`` uses to pick the probe LR. It lives
here, with no torch or numpy import, because two torch-free readers need the very same rule:
``analysis.results_io`` re-checks every ``results.csv`` test row's LR against its val rows, and
the long-lived queue process calls ``results_io`` (``commit_staged``, ``rows_state``). One function,
imported by both sides, means the writer's choice and the reader's check cannot drift apart.
``linear_probe`` re-exports it, so ``linear_probe.select_lr`` is this function.
"""

from collections.abc import Mapping, Sequence


def select_lr(val_correct: Mapping[float, Sequence[int]]) -> float:
    """The LR with the largest sum of val correct-counts over seeds; ties go to the smaller LR."""
    best_lr, best = None, -1
    for lr in sorted(val_correct):
        total = sum(int(c) for c in val_correct[lr])
        if total > best:
            best_lr, best = lr, total
    if best_lr is None:
        raise ValueError("no learning rates to choose from")
    return best_lr
