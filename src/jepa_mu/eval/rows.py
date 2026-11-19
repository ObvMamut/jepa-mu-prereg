"""Endpoint rows: one evaluated checkpoint's measurements as ``results.csv`` rows (plan Task 17).

Spec: digest A G-A3 (RD-A3), G-A8 (RD-A8, the row side), G-A16 and T12; digest B G11-G13;
digest C G-2 (RD-C2) and G-7; controller rulings X4 and X5; plan rulings R2, R5 and R15; the
controller's parked findings for Task 17.

**Where this sits.** The CPU stage (Task 27) fits the probes, runs kNN and the audit's null, and
hands the plain results to :func:`endpoint_rows`, one call per retained checkpoint; a seed 0 that
diverged before H_fix gets :func:`hfix_diverged_rows` for its missing ``hfix`` checkpoint. The
rows of all the run's checkpoints then go to ``analysis.results_io.stage_rows`` as one batch.
This module only *formats*: it imports nothing from the stages, kNN or the audit (their results
arrive as plain values in :class:`EndpointInputs`), and nothing here loads torch or numpy.
``results_io`` stays the one judge of a row (``validate_row`` and the batch rules); this module
refuses early, with the reason, whatever that judge would refuse later.

**Which rows.** ``results_io.expected_rows`` is the one statement of the rows a run has, so the
endpoints a checkpoint gets are read from it, never restated: per probed checkpoint, linear (9
``val_top1_acc`` rows, 3 LRs x 3 probe seeds, plus 3 ``top1_acc`` test rows at the chosen LR) and
knn10/20/200; an Arm P primary adds the retrieval audit's ``mrr`` and ``top1_acc`` rows; the P
seed-0 grid primary adds the attentive probe (9 + 3). So a P seed-0 final has 29 primary rows and
15 hfix rows. The inputs must match exactly: a missing endpoint, or one the checkpoint does not
have, is refused.

**Values** are fractions, ``correct / n`` as Python floats spelled by ``format_cell`` (``repr``:
``"0.0"``, never ``"0"``), so ``results_io`` recovers each val count exactly. A val row's
``n_test`` holds n_val (B G11); a retrieval row's holds n_medprobe, the audit's ``n``.

The run facts (05 cols 17-29), one set per (run, checkpoint)
-------------------------------------------------------------
``summary`` is ``train_summary.json`` with the run's **launch provenance** added by the caller:
``config_hash``, ``code_commit`` and ``env_fingerprint`` as recorded when the run was launched
(``meta.json`` / the budget ledger). They are never the evaluation's own HEAD: 05 col 28 is "HEAD
at launch", and ``results_io`` keeps these columns constant per (run, checkpoint), so a P7
re-evaluation at a later commit must write the same cells to fill a missing row.

**An Arm P primary's facts are the primary's own** (R-T17a; C G-7 "seed 0's primary row then
reads exactly like seeds 1-2's", C G-3 ``primary_gpu_s`` = "the compute that produced the
primary", 05 col 17 "actual, not cap"). Seed 0 continues past its plateau decision e_p to the cap
(H_fix), so its *run* trained longer than the weights its primary rows describe. Every Arm P
primary, final or anchor and any seed, therefore reads Task 12's primary fields; the hfix rows,
Arm S and Arm R read the whole run's:

==================  ==========================================  =============================
column              Arm P primary                               hfix, Arm S, Arm R
==================  ==========================================  =============================
``stopped_by``      ``primary_stopped_by``                      ``stopped_by`` (R: ``""``)
``epochs_trained``  ``plateau_epoch`` (e_p) if that is          ``epochs_trained``
                    ``plateau``, else ``epochs_trained``
``train_gpu_h``     ``primary_gpu_s / 3600``                    ``gpu_s / 3600``
==================  ==========================================  =============================

* ``stopped_by``: the hfix rows read how the run ended (the hfix weights are the cap's); Arm S
  is verbatim, ``hard_ceiling`` included (X4); Arm R trains nothing (R2).
* ``plateau_epoch`` is the epoch at whose end the plateau rule fired, which is what a seed-1
  plateau run trains (``epochs_trained == plateau_epoch``), so seed 0's primary row equals seed
  1's at the same e_p and the same primary compute. Without a plateau (``epoch_cap``, or a
  divergence before e_p) the primary stopped where the run's primary decision did.
* Both GPU-second fields are the trainer's own clock. The GPU eval stage's time is charged
  through the attempt's ``wall_s`` and reported from ``eval/gpu_stage.json`` (R5); it never
  reaches this column.
* Thermal context (R-T17b), 05 cols 20-22: ``peak_vram_gib`` = ``peak_vram_bytes / 2**30``;
  ``throttle_pct`` and ``median_sm_clock_mhz`` from the summary's ``thermal`` block.
  * **Arm R** has no training window, so its three cells are empty on any device.
  * **A trained run's summary must carry both keys**. Their absence is a producer bug and is
    refused.
  * A ``None`` value gives an empty cell and the row is accepted: the CPU has no GPU, and a CUDA
    run with no busy (>= 50% utilization) sample has no throttle or clock to report. That cannot
    be recovered once ``train_summary.json`` is final.
* Mediator columns 23-26 (G-A16) come from the caller as cells (``mediators``): all four for Arm
  P, the snapshot at the evaluated checkpoint's step; empty for sup and rand.

Status and note
---------------
* **RD-A3.** A flagged retrieval audit sets ``status=flagged_degenerate`` on **every** row of the
  run's primary checkpoint (linear, kNN, attentive, retrieval), with ``note=retrieval_flag``. The
  hfix rows stay ``ok``: the audit reads the primary only. (The cell flag, at least 1 of 3 runs,
  is derived in the analysis, never stored.)
* **RD-A8.** ``nonfinite`` means a non-finite value somewhere in the checkpoint's cache, the
  audit views included (controller ruling: they live in the checkpoint's cache too). Then no
  probe was fit: linear, kNN and attentive report the train-majority class's share (the test
  share on test and kNN rows, the val share on every val row; so the 3 LRs tie and
  ``select_lr`` picks ``PROBE_LRS[0]`` = 0.0003, the test rows' ``probe_lr``); the retrieval rows
  are empty (NaN) and flagged; every row of the checkpoint is noted ``nonfinite_features``. An
  Arm P primary is therefore flagged on all its rows, as under RD-A3; an hfix, Arm S or Arm R
  checkpoint has no audit and stays ``ok``. A checkpoint with real probe values beside an empty
  retrieval has no legal row shape (the note covers a checkpoint's rows or none), so inputs that
  mix them are refused.
* **One note per row, by precedence:** ``hfix_diverged`` > ``nonfinite_features`` >
  ``retrieval_flag`` > ``""`` (:func:`_note`). A non-finite primary with a flagged audit (the
  audit can run on finite views) is noted ``nonfinite_features``, and flagged either way.
* ``excluded_prereg`` is never written here: no pre-registered exclusion rule produces it yet.

**RD-C2** (C G-2 (a), R15): a seed 0 whose summary records no ``hfix.pt`` (it diverged before or
after its plateau decision) has exactly 6 ``hfix`` rows, the linear test rows of probe seeds 0-2
and knn10/20/200, each with ``value=""``, ``probe_lr=""``, ``n_test=""``,
``stopped_by=diverged`` and ``note=hfix_diverged``, and no val rows. There are no weights, hence
no snapshot: their mediator cells are empty. The primary is unaffected.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from jepa_mu.analysis.results_io import (
    CHECKPOINTS,
    COLUMNS,
    DEDUPE_KEY,
    KNN_ENDPOINTS,
    MEDIATOR_COLUMNS,
    expected_rows,
    hfix_diverged,
    row_id,
)
from jepa_mu.eval.lr_select import select_lr
from jepa_mu.eval.protocol import KNN_KS, LAYER, PROBE_LRS, PROBE_SEEDS
from jepa_mu.runner.plan import RunId, parse_run_id
from jepa_mu.utils.log import format_cell, utc_now

if TYPE_CHECKING:
    from jepa_mu.eval.linear_probe import ProbeResult
    from jepa_mu.runner.resolve import RunConfig

# The fields of eval.retrieval_audit.AuditResult: Task 27 passes dataclasses.asdict of it. Only
# mrr, top1, flagged and n reach the rows; null_p999 and null_degenerate are the sidecar's (X5).
AUDIT_KEYS = ("mrr", "top1", "null_p999", "flagged", "null_degenerate", "n")
LAUNCH_KEYS = ("config_hash", "code_commit", "env_fingerprint")  # 05 cols 27-29, at launch
GIB = 2**30
_ENDPOINT = DEDUPE_KEY.index("endpoint")
_CHECKPOINT = DEDUPE_KEY.index("checkpoint")


@dataclass(frozen=True)
class EndpointInputs:
    """One checkpoint's evaluation results, as plain values (module docstring).

    ``linear``/``attentive``: the 9-fit protocol's result (3 LRs x probe seeds 0-2, test read);
    ``knn``: correct test counts per k in ``KNN_KS``; ``audit``: ``AuditResult`` as a mapping
    (``AUDIT_KEYS``). ``n_val``/``n_test`` are the split sizes behind every fraction.

    ``nonfinite`` (RD-A8): the checkpoint's cache holds a non-finite value. Then no probe was
    fit (``linear``, ``knn`` and ``attentive`` are None) and ``majority_shares`` holds the
    train-majority class's ``"val"`` and ``"test"`` shares, each an exact count over its split
    (Task 27 computes them; other keys are ignored). ``audit`` may still be given, from finite
    audit views; its values are not written, since RD-A8 files the retrieval rows empty.
    """

    checkpoint: Literal["primary", "hfix"]
    n_val: int
    n_test: int
    linear: ProbeResult | None
    knn: Mapping[int, int] | None
    attentive: ProbeResult | None
    audit: Mapping[str, float | bool] | None
    nonfinite: bool
    majority_shares: Mapping[str, float] | None

    def __post_init__(self) -> None:
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"checkpoint {self.checkpoint!r} not in {CHECKPOINTS}")
        for name in ("n_val", "n_test"):
            _count(getattr(self, name), 1, math.inf, name)
        if not isinstance(self.nonfinite, bool):
            raise TypeError(f"nonfinite must be a bool, got {self.nonfinite!r}")
        if not self.nonfinite:
            if self.majority_shares is not None:
                raise ValueError(
                    "majority_shares are RD-A8's values; only a non-finite checkpoint has them"
                )
            return
        # RD-A8: a non-finite checkpoint is never probed, so its values cannot be mixed with
        # real ones (the note covers all of a checkpoint's rows or none).
        fitted = [n for n in ("linear", "knn", "attentive") if getattr(self, n) is not None]
        if fitted:
            raise ValueError(
                f"RD-A8: a non-finite checkpoint fits no probe, but {fitted} were given; its "
                "values are the train-majority shares"
            )
        if self.majority_shares is None:
            raise ValueError("RD-A8: a non-finite checkpoint needs majority_shares (val, test)")
        _majority_count(self, "val")
        _majority_count(self, "test")


def _count(v: object, lo: float, hi: float, what: str) -> int:
    """``v`` as an int in ``[lo, hi]`` (numpy ints accepted; bools and floats refused)."""
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not lo <= v <= hi:
        raise ValueError(f"{what}: {v!r} is not an int in [{lo}, {hi}]")
    return int(v)


def _fraction(v: object, what: str) -> float:
    """``v`` as a finite Python float in [0, 1]."""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise TypeError(f"{what}: {v!r} is not a number")
    f = float(v)
    if not 0.0 <= f <= 1.0:  # NaN fails too
        raise ValueError(f"{what}: {f!r} is not a fraction in [0, 1]")
    return f


def _majority_count(inputs: EndpointInputs, split: Literal["val", "test"]) -> int:
    """RD-A8: the majority class's count on ``split``, recovered exactly from its share."""
    shares = inputs.majority_shares or {}
    if split not in shares:
        raise ValueError(f"RD-A8: majority_shares has no {split!r} share")
    n = inputs.n_val if split == "val" else inputs.n_test
    share = _fraction(shares[split], f"majority_shares[{split!r}]")
    c = round(share * n)
    if c / n != share:
        raise ValueError(f"RD-A8: the {split} share {share!r} is not a count over n_{split}={n}")
    return c


# --------------------------------------------------------------------------- note and facts


def _note(*, hfix_diverged: bool, nonfinite: bool, retrieval_flag: bool) -> str:
    """One note per row, by precedence: hfix_diverged > nonfinite_features > retrieval_flag."""
    if hfix_diverged:  # RD-C2
        return "hfix_diverged"
    if nonfinite:  # RD-A8
        return "nonfinite_features"
    if retrieval_flag:  # RD-A3
        return "retrieval_flag"
    return ""


def _float_or_empty(v: object, what: str) -> str:
    if v is None:
        return ""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise TypeError(f"{what}: {v!r} is not a number")
    return format_cell(float(v))  # NaN -> "", which a CUDA row then refuses


def _int_or_empty(v: object, what: str) -> str:
    if v is None:
        return ""
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not float(v).is_integer():
        raise ValueError(f"{what}: {v!r} is not an integer")
    return str(int(v))


def _training(run: RunId, summary: Mapping, checkpoint: str, where: str) -> dict[str, str]:
    """05 cols 17-19 (the module docstring's table): an Arm P primary's own, else the run's."""
    # R-T17a: every Arm P primary (final or anchor, any seed) describes the primary's weights,
    # so seed 0's primary reads like seed 1's although seed 0 trained on to the cap.
    primary = run.arm == "jepa" and checkpoint == "primary"
    if run.arm == "rand":
        stopped = ""  # R2: Arm R trains nothing
    else:
        field = "primary_stopped_by" if primary else "stopped_by"
        stopped = summary.get(field)
        if not isinstance(stopped, str) or not stopped:
            raise ValueError(
                f"{where}: train_summary {field} is {stopped!r}; the {checkpoint} rows need it"
            )
    epochs_field = "plateau_epoch" if primary and stopped == "plateau" else "epochs_trained"
    gpu_field = "primary_gpu_s" if primary else "gpu_s"
    epochs, gpu_s = summary.get(epochs_field), summary.get(gpu_field)
    if (
        isinstance(gpu_s, bool)
        or not isinstance(gpu_s, numbers.Real)
        or not (math.isfinite(gpu_s) and gpu_s >= 0)
    ):
        raise ValueError(f"{where}: train_summary {gpu_field} {gpu_s!r} is not seconds >= 0")
    return {
        "epochs_trained": str(
            _count(epochs, 0, math.inf, f"{where}: train_summary {epochs_field}")
        ),
        "stopped_by": stopped,  # verbatim: hard_ceiling is never relabelled epoch_cap (X4)
        "train_gpu_h": format_cell(float(gpu_s) / 3600.0),  # the trainer's clock only (R5)
    }


def _thermal(run: RunId, summary: Mapping, where: str) -> dict[str, str]:
    """05 cols 20-22 (R-T17b): Arm R's are empty; a trained run's come from its summary."""
    if run.arm == "rand":  # no training window, on any device
        return {"peak_vram_gib": "", "throttle_pct": "", "median_sm_clock_mhz": ""}
    missing = [k for k in ("peak_vram_bytes", "thermal") if k not in summary]
    if missing:
        raise ValueError(
            f"{where}: train_summary.json lacks {missing} (a trained run carries them)"
        )
    peak, thermal = summary["peak_vram_bytes"], summary["thermal"]
    if thermal is None:  # no GPU log (the CPU): gpu_log.summarize never ran
        thermal = {"throttle_pct": None, "median_sm_clock_mhz": None}
    absent = [k for k in ("throttle_pct", "median_sm_clock_mhz") if k not in thermal]
    if absent:
        raise ValueError(f"{where}: the train_summary thermal block lacks {absent}")
    # A None value (no >= 50%-busy sample) is an empty cell: unrecoverable once the summary is
    # final, so the row is accepted.
    return {
        "peak_vram_gib": _float_or_empty(None if peak is None else peak / GIB, "peak_vram_bytes"),
        "throttle_pct": _float_or_empty(thermal["throttle_pct"], "throttle_pct"),
        "median_sm_clock_mhz": _int_or_empty(thermal["median_sm_clock_mhz"], "median_sm_clock_mhz"),
    }


def _facts(
    run: RunId, summary: Mapping, checkpoint: str, mediators: Mapping[str, str], where: str
) -> dict[str, str]:
    """05 cols 17-29 for every row of one (run, checkpoint) (module docstring)."""
    missing = [k for k in LAUNCH_KEYS if not isinstance(summary.get(k), str) or not summary[k]]
    if missing:
        raise ValueError(
            f"{where}: the summary lacks the run's launch provenance {missing} (meta.json / the "
            "ledger at launch; never the evaluation's own HEAD)"
        )
    unknown = sorted(set(mediators) - set(MEDIATOR_COLUMNS))
    if unknown:
        raise ValueError(f"{where}: mediators {unknown} are not columns {MEDIATOR_COLUMNS}")
    if run.arm == "jepa":
        if set(mediators) != set(MEDIATOR_COLUMNS):
            raise ValueError(f"{where}: Arm P rows need all mediator columns {MEDIATOR_COLUMNS}")
    elif any(v != "" for v in mediators.values()):
        raise ValueError(f"{where}: {run.arm} runs have no mediator columns (05 cols 23-26)")
    return {
        **_training(run, summary, checkpoint, where),
        **_thermal(run, summary, where),
        **{c: mediators.get(c, "") for c in MEDIATOR_COLUMNS},
        **{k: summary[k] for k in LAUNCH_KEYS},
    }


class _Rows:
    """The cells every row of one (run, checkpoint) shares; ``add`` appends one slot's row."""

    def __init__(
        self, cfg: RunConfig, run: RunId, checkpoint: str, facts: Mapping[str, str], **flags: str
    ) -> None:
        self.common = {
            "timestamp_utc": utc_now(),
            "phase": run.phase,
            "run_id": cfg.run.run_id,
            "cell_id": run.cell_id,
            "domain": cfg.dataset.domain,
            "dataset": run.dataset,
            "backbone": run.backbone,
            "arm": run.arm,
            "train_seed": str(run.seed),
            "layer": LAYER,
            "checkpoint": checkpoint,
            **facts,
            **flags,  # status, note
        }
        self.rows: list[dict[str, str]] = []

    def add(
        self, endpoint: str, probe_seed: int, metric: str, probe_lr: str, value: str, n: str
    ) -> None:
        row = {
            **self.common,
            "endpoint": endpoint,
            "probe_seed": str(probe_seed),
            "metric": metric,
            "value": value,
            "n_test": n,
            "probe_lr": probe_lr,
        }
        row["row_id"] = row_id(row)
        self.rows.append({c: row[c] for c in COLUMNS})


# --------------------------------------------------------------------------- inputs


def _endpoints(cfg: RunConfig, summary: Mapping, checkpoint: str) -> frozenset[str]:
    """The endpoints ``expected_rows`` gives this checkpoint (the one statement of the row set)."""
    keys = expected_rows(
        cfg.run.run_id,
        kind=cfg.run.kind,
        hfix=cfg.horizon.hfix,
        hfix_diverged=hfix_diverged(cfg, summary),
        attentive=cfg.attentive,  # RD-C6: no attentive endpoint once ladder item 2 dropped it
    )
    return frozenset(k[_ENDPOINT] for k in keys if k[_CHECKPOINT] == checkpoint)


def _check_inputs(inputs: EndpointInputs, endpoints: frozenset[str], where: str) -> None:
    """Exactly the results this checkpoint's endpoints need (RD-A8's missing probes aside)."""
    parts = {
        "linear": "linear" in endpoints,
        "knn": bool(endpoints & set(KNN_ENDPOINTS)),
        "attentive": "attentive" in endpoints,
        "audit": "retrieval" in endpoints,
    }
    for name, needed in parts.items():
        given = getattr(inputs, name) is not None
        if given and not needed:
            raise ValueError(f"{where}: {name} given, but this checkpoint has no {name} rows")
        # RD-A8 fits no probe; an audit missing on a finite checkpoint is not "non-finite"
        if needed and not given and not inputs.nonfinite:
            raise ValueError(f"{where}: {name} is missing; this checkpoint has {name} rows")


def _probe_counts(
    result: ProbeResult, inputs: EndpointInputs, what: str
) -> tuple[dict[float, tuple[int, ...]], tuple[int, ...], float]:
    """(val counts per LR, test counts, chosen LR) of a full 9-fit result, checked."""
    if set(result.val_correct) != set(PROBE_LRS):
        raise ValueError(f"{what}: LRs {sorted(result.val_correct)}, want {list(PROBE_LRS)}")
    seeds, test = len(PROBE_SEEDS), result.test_correct
    if (
        test is None
        or len(test) != seeds
        or any(len(v) != seeds for v in result.val_correct.values())
    ):
        # e.g. a sweep's result: probe seed 0 only, test never read
        raise ValueError(f"{what}: want the probe seeds {PROBE_SEEDS}, each with its test read")
    if result.n_val != inputs.n_val or result.n_test != inputs.n_test:
        raise ValueError(
            f"{what}: n_val/n_test {result.n_val}/{result.n_test} != the checkpoint's "
            f"{inputs.n_val}/{inputs.n_test}"
        )
    val = {
        lr: tuple(_count(c, 0, inputs.n_val, f"{what} val") for c in result.val_correct[lr])
        for lr in PROBE_LRS
    }
    chosen = select_lr(val)
    if result.chosen_lr != chosen:
        raise ValueError(f"{what}: chosen_lr {result.chosen_lr} != select_lr {chosen}")
    return val, tuple(_count(c, 0, inputs.n_test, f"{what} test") for c in test), chosen


def _knn_counts(knn: Mapping[int, int], n_test: int, where: str) -> dict[int, int]:
    if set(knn) != set(KNN_KS):
        raise ValueError(f"{where}: kNN counts for k in {sorted(knn)}, want {list(KNN_KS)}")
    return {k: _count(knn[k], 0, n_test, f"{where} knn{k}") for k in KNN_KS}


def _audit_values(audit: Mapping[str, float | bool], where: str) -> tuple[str, str, str, bool]:
    """(mrr, top1, n, flagged) cells of an ``AuditResult`` mapping."""
    if set(audit) != set(AUDIT_KEYS):
        raise ValueError(f"{where}: audit keys {sorted(audit)}, want AuditResult's {AUDIT_KEYS}")
    flagged = audit["flagged"]
    if not isinstance(flagged, bool):
        raise TypeError(f"{where}: audit flagged {flagged!r} is not a bool")
    return (
        format_cell(_fraction(audit["mrr"], f"{where} audit mrr")),
        format_cell(_fraction(audit["top1"], f"{where} audit top1")),
        str(_count(audit["n"], 1, math.inf, f"{where} audit n")),
        flagged,
    )


# --------------------------------------------------------------------------- the rows


def endpoint_rows(
    cfg: RunConfig, summary: Mapping, inputs: EndpointInputs, mediators: Mapping[str, str]
) -> list[dict[str, str]]:
    """``inputs.checkpoint``'s rows in ``results_io.COLUMNS`` (module docstring).

    ``summary`` is ``train_summary.json`` plus the run's launch provenance (``LAUNCH_KEYS``);
    ``mediators`` holds columns 23-26 as cells (all four for Arm P, empty for sup and rand).
    Raises ``ValueError`` for a checkpoint the run has no rows at (a sweep, an absent hfix), for
    an hfix checkpoint RD-C2 left without weights (that is :func:`hfix_diverged_rows`), and for
    inputs that do not match the checkpoint's endpoints.
    """
    run = parse_run_id(cfg.run.run_id)
    ckpt = inputs.checkpoint
    where = f"{run} {ckpt}"
    if ckpt == "hfix" and hfix_diverged(cfg, summary):
        raise ValueError(
            f"{where}: seed 0 diverged and left no hfix.pt (RD-C2); its hfix rows are "
            "hfix_diverged_rows'"
        )
    endpoints = _endpoints(cfg, summary, ckpt)
    if not endpoints:
        raise ValueError(f"{where}: a {cfg.run.kind} run has no {ckpt} rows")
    _check_inputs(inputs, endpoints, where)
    audit = None if inputs.audit is None else _audit_values(inputs.audit, where)
    flag = audit is not None and audit[3]
    # RD-A3 (a flagged audit) and RD-A8 (no finite features) flag every row of an audited
    # checkpoint, i.e. an Arm P primary; the note says which, by _note's precedence.
    flagged = "retrieval" in endpoints and (inputs.nonfinite or flag)
    out = _Rows(
        cfg,
        run,
        ckpt,
        _facts(run, summary, ckpt, mediators, where),
        status="flagged_degenerate" if flagged else "ok",
        note=_note(hfix_diverged=False, nonfinite=inputs.nonfinite, retrieval_flag=flag),
    )

    def frac(c: int, n: int) -> str:
        return format_cell(c / n)

    n_val, n_test = inputs.n_val, inputs.n_test
    probed = [e for e in ("linear", "attentive") if e in endpoints]
    if inputs.nonfinite:  # RD-A8: the train-majority class's shares stand in for every probe
        c_val, c_test = _majority_count(inputs, "val"), _majority_count(inputs, "test")
        tied = {lr: (c_val,) * len(PROBE_SEEDS) for lr in PROBE_LRS}
        majority = (tied, (c_test,) * len(PROBE_SEEDS), select_lr(tied))  # PROBE_LRS[0]
        counts = dict.fromkeys(probed, majority)
        knn = dict.fromkeys(KNN_KS, c_test)
    else:
        counts = {e: _probe_counts(getattr(inputs, e), inputs, f"{where} {e}") for e in probed}
        knn = _knn_counts(inputs.knn, n_test, where)
    for endpoint, (val, test, chosen) in counts.items():
        for lr in PROBE_LRS:
            for i, ps in enumerate(PROBE_SEEDS):
                out.add(endpoint, ps, "val_top1_acc", repr(lr), frac(val[lr][i], n_val), str(n_val))
        for i, ps in enumerate(PROBE_SEEDS):
            out.add(endpoint, ps, "top1_acc", repr(chosen), frac(test[i], n_test), str(n_test))
    for k, name in zip(KNN_KS, KNN_ENDPOINTS, strict=True):
        out.add(name, -1, "top1_acc", "", frac(knn[k], n_test), str(n_test))
    if "retrieval" in endpoints:
        if inputs.nonfinite:  # RD-A8: retrieval files NaN: no value, hence no n behind it
            mrr = top1 = n = ""
        else:
            mrr, top1, n, _ = audit
        out.add("retrieval", -1, "mrr", "", mrr, n)
        out.add("retrieval", -1, "top1_acc", "", top1, n)
    return out.rows


def hfix_diverged_rows(cfg: RunConfig, summary: Mapping) -> list[dict[str, str]]:
    """RD-C2 (R15): the 6 ``hfix`` rows of a seed 0 that left no ``hfix.pt``.

    Linear test rows for probe seeds 0-2 and knn10/20/200, each ``value=""``, ``probe_lr=""``,
    ``n_test=""``, ``stopped_by=diverged``, ``status=ok``, ``note=hfix_diverged``; no val rows,
    and empty mediator cells (no weights, no snapshot). Raises ``ValueError`` unless
    ``results_io.hfix_diverged(cfg, summary)`` holds and the summary says the run diverged.
    """
    run = parse_run_id(cfg.run.run_id)
    where = f"{run} hfix"
    if not hfix_diverged(cfg, summary):
        raise ValueError(
            f"{where}: not a seed-0 continuation without hfix.pt (RD-C2); hfix "
            f"{cfg.horizon.hfix}, hfix_path {summary.get('hfix_path')!r}"
        )
    if summary["stopped_by"] != "diverged":
        raise ValueError(
            f"{where}: no hfix.pt, but stopped_by is {summary['stopped_by']!r}, not diverged "
            "(RD-C2: only a divergence leaves no H_fix checkpoint)"
        )
    out = _Rows(
        cfg,
        run,
        "hfix",
        _facts(run, summary, "hfix", dict.fromkeys(MEDIATOR_COLUMNS, ""), where),
        status="ok",
        note=_note(hfix_diverged=True, nonfinite=False, retrieval_flag=False),
    )
    for ps in PROBE_SEEDS:
        out.add("linear", ps, "top1_acc", "", "", "")
    for name in KNN_ENDPOINTS:
        out.add(name, -1, "top1_acc", "", "", "")
    return out.rows
