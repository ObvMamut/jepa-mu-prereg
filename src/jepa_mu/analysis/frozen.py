"""Frozen thresholds, the filed predictions and the registry of frozen readings (plan Task 1).

Three things live here so the analysis, the gates and the scorecard cannot drift apart:

* **Thresholds** of H1-H5, θ\\* and T_b, the bootstrap sizes, the pooling weights and the
  analysis ids. Each value is the preregistration's (tag ``prereg-v1``), never re-derived;
  ``tests/analysis/test_analysis_frozen.py`` parses every one out of ``prereg/preregistration.md``
  (§5, §6.1, §10.6) and ``prereg/predictions-v1.csv`` (§7) and compares.
* **The filed predictions**, read through :func:`load_predictions`, which refuses a file whose
  sha256 is not the one ``prereg/MANIFEST-v1.sha256`` lists. μ reaches the analysis through this
  CSV and nowhere else: this package imports nothing from ``jepa_mu.mu`` (digest B R2), and a
  guard test pins that.
* **READINGS**: the 27 frozen readings (rulings X0.2, X0.3). Each is a place where the frozen
  text admits two readings. Each is implemented as its one recommended reading, with no flag, no
  config key and no second code path, so the choice is visibly made before any grid data exist.
  The owner modules carry the ID in a comment at the implementing code; the user page
  (``docs/superpowers/phase3-user-review.md``) lists them; amendment 1 files the confirmed set.

Why one module and a sha check. A threshold that two modules each retype can differ by a digit;
a predictions file edited after the freeze would change T_b and the H2 classes without a trace.
The manifest line is the freeze's own record of the file, so the loader compares against it and
never against a hash held in code.
"""

import csv
import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[3]
PREDICTIONS = REPO_ROOT / "prereg/predictions-v1.csv"
MANIFEST = REPO_ROOT / "prereg/MANIFEST-v1.sha256"
_PREDICTIONS_KEY = "prereg/predictions-v1.csv"  # the path the manifest lists it under

# --------------------------------------------------------------------------- thresholds (§5)

H1_RHO_DOM = 0.5  # within-domain rho >= +0.5 in >= 2 of 3 domains
H2_BA = 0.75  # balanced sign accuracy, chance 0.5
H2_FALSIFY_LB = 0.5  # a scored domain counts toward falsification iff its BA CI lower bound <= this
H2_MIN_RESOLVABLE = 12  # fewer sign-resolvable cells of 24: H2 is "underpowered"
H2_MIN_SCORED = 6  # a domain is scored with >= this many resolvable cells
H3_SHARE = 0.60  # main effects' share of non-seed variance
H4_HOLD = 0.7  # L1 holds at rho >= this
H4_FAIL = 0.4  # L1 / L2 fail below this
H4_MED_MARGIN = 0.1  # mediation: |rho(trajectory, d)| >= |rho(mu, d)| - this
H5_MARGIN = 0.10  # mu beats each control by >= this
GLOBAL_RHO = 0.7  # the secondary global cross-domain Spearman gate

# --------------------------------------------------------------------------- bootstrap (§10.6)

B_MAIN = 10_000
B_H3 = 2_000
# analysis_id of ``SeedSequence([20261118, protocol.ANALYSIS_NS, analysis_id, *extra])``.
AID = {
    "cell": 1,
    "h1": 2,
    "h2": 3,
    "h3": 4,
    "h4": 5,
    "h5": 6,
    "frac_eq": 7,
    "audit": 8,
    "anchor": 9,
}

# --------------------------------------------------------------------------- θ* and T_b (§6.1, §7)

# Per-domain median ``frac_unstable`` of the primary cells, frozen as printed (12 dp). The audio
# median is the mean of two cells, 0.9992267688115 in float64, filed as ...812; the classes agree
# (a test pins it). Never recomputed, not after a gate-3 swap or drop (§6.1).
THETA_STAR = {"ts": 0.984649658203, "audio": 0.999226768812, "tab": 0.874209933811}
# ``pred_factor_scalar`` per backbone: H3b's predictor-side ordering (descending T_b).
T_B = {"b1": 8.87983741426, "b2": 27.0868267037, "b3": 13.416195077}
DOMAIN_ORDER = ("ts", "audio", "tab")
# Cells per domain on the 24-cell grid; the pooling weights (9, 6, 9)/24 of §10.6.
DOMAIN_WEIGHTS = {"ts": 9, "audio": 6, "tab": 9}


# --------------------------------------------------------------------------- predictions


def _manifest_sha(manifest: Path, key: str) -> str:
    """The sha256 ``manifest`` lists for ``key`` (sha256sum format: ``<64 hex>  <path>``)."""
    found = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if name == key:
            found.append(digest)
    if len(found) != 1:
        raise ValueError(f"{manifest}: expected one line for {key}, found {len(found)}")
    return found[0]


def load_predictions(path: Path = PREDICTIONS) -> list[dict[str, str]]:
    """The 77 rows of ``predictions-v1.csv`` as dicts of strings, if its sha256 is the manifest's.

    The bytes are read once, checked, and parsed from those same bytes, so the file cannot change
    between the check and the parse. The expected digest is the freeze manifest's line for
    ``prereg/predictions-v1.csv``, wherever ``path`` points (a copy with one byte changed raises).
    Raises ``ValueError`` on a mismatch or a manifest without exactly one such line.
    """
    expected = _manifest_sha(MANIFEST, _PREDICTIONS_KEY)
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(
            f"{path}: sha256 {digest} is not the {expected} that {MANIFEST.name} lists for "
            f"{_PREDICTIONS_KEY}"
        )
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


# --------------------------------------------------------------------------- readings

Stakes = Literal["verdict", "seed", "g3", "secondary", "values", "bookkeeping", "interpretation"]


@dataclass(frozen=True)
class Reading:
    """One frozen reading. ``gap`` is the digest's gap tag (``G-A2``, ``G1``, ``G-1``)."""

    rid: str
    gap: str
    owners: tuple[str, ...]  # modules under ``src/jepa_mu/`` that carry ``rid`` in a comment
    question: str
    reading: str
    stakes: Stakes
    superseded_by: str | None = None


def _readings(*rows: Reading) -> Mapping[str, Reading]:
    ids = [r.rid for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate reading ids: {ids}")
    return MappingProxyType({r.rid: r for r in sorted(rows, key=lambda r: r.rid)})


READINGS: Mapping[str, Reading] = _readings(
    # ----- A: evaluation endpoints (digest A) -----
    Reading(
        "RD-A2",
        "G-A2",
        ("eval/retrieval_audit.py",),
        "With index tie-breaks, exact collapse gives an observed MRR equal to every permuted MRR, "
        'so "below the 99.9th percentile" is False. Which comparison flags a cell?',
        "Keep the strict `<`. Every MRR, observed and null, is `math.fsum(1.0/ranks)/n` (correctly "
        "rounded, so every permutation of one multiset gives the same double). Flagged = "
        '`mrr < np.percentile(null, 99.9, method="linear")`. `null_degenerate = '
        "bool(null.max() == null.min())` is recorded and labelled exploratory.",
        "interpretation",
    ),
    Reading(
        "RD-A3",
        "G-A3",
        ("eval/rows.py", "analysis/benefit.py"),
        "A cell flags degenerate retrieval, but it has 3 Arm P runs, each with its own audit. "
        "How does one cell flag come from three run audits?",
        "Per run: `status=flagged_degenerate` on every row of that run's primary checkpoint "
        "(linear, kNN, attentive, retrieval); hfix rows stay `ok`. Per cell: derived in the "
        "analysis, never stored; flagged iff at least 1 of the 3 runs is, and k/3 is reported.",
        "interpretation",
    ),
    Reading(
        "RD-A4",
        "G-A4",
        ("eval/retrieval_audit.py",),
        'The audit says "n = 2,048", but the medprobe subset is the whole train split (900 or '
        "1,075 rows) for four alternates. What is n?",
        "n = len(medprobe): the permutations run over n and the masks are built for n rows (4 "
        "batches, the last of 132 at n = 900). It matters only if gate 3 substitutes an alternate.",
        "interpretation",
    ),
    Reading(
        "RD-A7",
        "G-A7",
        ("eval/attentive.py",),
        "The attentive probe's internals are not fully specified. Which LayerNorm, attention "
        "parameterization, init and parameter count?",
        "One `nn.LayerNorm(d)` (affine, eps 1e-5) on the token set, feeding keys and values; "
        "queries are not normalized. The `nn.MultiheadAttention(d, 4, bias=True)` "
        "parameterization. Init in order from the probe's CPU torch generator: queries "
        "`normal_(0, 0.02)`, `in_proj_weight` `xavier_uniform_`, `out_proj.weight` "
        "`kaiming_uniform_(a=sqrt(5))`, the head Linear by `_init_linear`; biases 0, LN at 1/0. "
        "The reported count is every parameter, b_k included: 4d + 2d + (4d^2 + 4d) + (4dC + C).",
        "interpretation",
    ),
    Reading(
        "RD-A8",
        "G-A8",
        ("eval/stage.py", "eval/rows.py"),
        'The spec says non-finite features are "probed like any other", but a NaN poisons batch '
        "norm and makes the argmax arbitrary. What does a checkpoint with non-finite features get?",
        "If any value in any split of the checkpoint's cache is non-finite: linear, kNN and "
        "attentive predict the train-majority class (ties to the smallest index), so each value "
        "is that class's share of test; retrieval files NaN and `flagged_degenerate`; the rows "
        "carry `note=nonfinite_features` and the counts go in `meta.json`.",
        "values",
    ),
    Reading(
        "RD-A9",
        "G-A9",
        ("eval/retrieval_audit.py",),
        "How are the masked views pooled on B2 and B3, where the encoder also returns "
        "mask-filled positions?",
        "The mean over every position the encoder returns: the visible tokens for B1, all T for "
        "B2 and B3 (mask-filled ones included); `encode_pooled` with `visible_idx`, unchanged. "
        'It is the literal "mean over tokens"; it affects the B2/B3 MRR scale and the flag only.',
        "interpretation",
    ),
    # ----- B: analysis (digest B; rulings §2) -----
    Reading(
        "RD-B1",
        "G1",
        ("analysis/stats.py", "analysis/confirm.py"),
        'In H2\'s "positives and negatives resampled separately", are the positives the cells '
        "with benefit > 0, or the cells predicted positive?",
        "True-class strata: the positives are the cells whose benefit sign is positive. TPR* and "
        "TNR* are then always defined, and a one-predicted-class domain gives BA* = 0.5 in every "
        'replicate, as the frozen rule "scored as filed: BA 0.5, CI {0.5}" requires.',
        "verdict",
    ),
    Reading(
        "RD-B2",
        "G2",
        (
            "analysis/stats.py",
            "analysis/confirm.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "The prereg pins the key, B and the replicate-outermost order, but not the order of the "
        "dataset, run and probe draws inside a replicate. Which order?",
        "One `resample_cell(rng, cell)` for every cell, drawing `ip = integers(0,3,3)`, "
        "`jp = integers(0,3,(3,3))`, `iS = integers(0,5,5)`, `jS = integers(0,3,(5,3))`. Per "
        "domain and replicate, `pick = integers(0,n_ds,n_ds)` over datasets in byte order, then "
        "each copy's cells in b1, b2, b3 order. H3 draws no datasets. H2 draws the positives, "
        "then the negatives, for every domain whose BA is defined, scored or not. Also report, "
        'with no extra randomness, the order-statistic band around each decisive bound ("MC-fragile"; '
        "report only).",
        "verdict",
    ),
    Reading(
        "RD-B3",
        "G3",
        ("analysis/stats.py",),
        'Does "with probe seeds nested" bind every bootstrap analysis, or only analysis 1?',
        "Two-stage resampling (training seeds, then probe seeds within them) in every nested "
        "analysis: ids 2 to 7 as well as 1.",
        "verdict",
    ),
    Reading(
        "RD-B4",
        "G4",
        (
            "analysis/benefit.py",
            "analysis/confirm.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "A cell with an incomplete seed set has no d as defined (n_P = 3, n_S = 5). Outside H2, "
        "what is it in the rank statistics?",
        'Drop it from every rank statistic and report it as "incomplete" with its partial Δ and '
        "d. The weights count the cells used; a replicate's dataset contributes its complete "
        "cells only; H3's mean squares are computed without it and the cell is disclosed.",
        "verdict",
    ),
    Reading(
        "RD-B5",
        "G5",
        ("analysis/benefit.py", "analysis/secondary.py"),
        'H3\'s v-bar is "the mean within-cell seed variance of d". Which variance?',
        "v-bar = Var*(Δ*) / s^2_pooled (the Δ bootstrap variance on the d scale). Both "
        "`var_d_boot` and `var_delta_boot` are filed; inside the B = 2,000 replicates v-bar is "
        "held at its full-data value.",
        "secondary",
    ),
    Reading(
        "RD-B6",
        "G6",
        ("analysis/secondary.py",),
        "What is H3's overall verdict from its parts (a) and (b)?",
        "Pass iff (a) passes AND (b) matches in at least 2 of 3 domains. Falsified iff "
        "sigma^2_BC > sigma^2_B + sigma^2_D, OR (at least 2 domains mismatch AND H1 passes). Not "
        "estimable iff every component is <= 0 and (b) does not falsify. Not supported otherwise.",
        "secondary",
    ),
    Reading(
        "RD-B7",
        "G7",
        ("analysis/secondary.py", "analysis/scorecard.py"),
        "What is H4's overall verdict from its per-domain links?",
        "Pass iff L1 holds in all 3 domains AND, in every domain, the mediation inequality holds "
        "or is uninformative. L1 fails: scoping null. L1 holds and L2 fails: mechanism null. "
        "Report every tree row whose condition holds.",
        "secondary",
    ),
    Reading(
        "RD-B8",
        "G8",
        ("analysis/robustness.py",),
        "How is the exploratory `frac_unstable_eq` reported?",
        "The per-domain Spearman with d and the pooled 9/6/9 value, each with a CI from analysis "
        "id 7 in RD-B2's draw order. No threshold, no verdict, never promoted.",
        "secondary",
    ),
    # ----- C: grid training (digest C) -----
    Reading(
        "RD-C1",
        "G-1",
        (),
        "Which seed cell integer does a swapped-in dataset take?",
        "Slot-keyed: the variant inherits the replaced slot's position. Superseded: the "
        "controller ruled RD-D5 (the literal row index in `cells.csv`) over it, so RD-C1 has no "
        "implementation of its own.",
        "seed",
        superseded_by="RD-D5",
    ),
    Reading(
        "RD-C2",
        "G-2",
        ("train/loop.py", "analysis/results_io.py", "eval/rows.py", "analysis/benefit.py"),
        "What is the H_fix row when seed 0 diverges, before or after e_p, with no H_fix "
        "checkpoint?",
        "There is no `hfix.pt`. The primary is unaffected (its frozen best weights are the e* "
        "weights). The run stages 6 `hfix` rows (linear test rows for probe seeds 0 to 2 with "
        '`probe_lr=""`, plus knn10/20/200), each `value=""`, `stopped_by=diverged`, '
        "`note=hfix_diverged`; that cell's Δ_fix is missing and reported.",
        "bookkeeping",
    ),
    Reading(
        "RD-C3",
        "G-3",
        ("runner/sweep.py",),
        'cap_S is "GPU-seconds at the plateau stop". What does a seed that never plateaued '
        "contribute?",
        "Its GPU-seconds at its primary stop decision: e_p if the plateau fired, the cap epoch "
        "if `epoch_cap`, the divergence epoch if `diverged` (`primary_gpu_s`). The mean is over "
        "3 seeds.",
        "bookkeeping",
    ),
    Reading(
        "RD-C4",
        "G-4",
        ("runner/sweep.py", "runner/grid.py"),
        "Do the sweep points' `lr` and the anchor's 1e-3 go in the frozen layer or in a derived "
        "file?",
        "In the frozen layer (`configs/runs/`). Derived files hold only values that appear "
        "mid-grid: the finals' winning `lr`, and `compute_cap_gpu_s` for S sweeps and S finals.",
        "bookkeeping",
    ),
    Reading(
        "RD-C5",
        "G-5",
        ("runner/grid.py",),
        "What happens if a grid run OOMs at the micro-batch fixed at gate 3?",
        "Treat it as environmental: re-execute with the same config, keeping `.failed.{n}`. If "
        "the OOM recurs, an amendment lowers that (cell, arm)'s micro-batch and re-runs the whole "
        "(cell, arm) set, sweep included, from step 0 (`--micro-batch-override CELL:ARM:N`, used "
        "only with an amendment number).",
        "bookkeeping",
    ),
    # ----- D: gates and queues (digest D) -----
    Reading(
        "RD-D1",
        "G-1",
        ("analysis/g3_cost.py",),
        'How does gate 3 project Arm S and cap_S from "its measured plateau epoch"?',
        "cap_S_proj is the P run's projected `cuda_gpu_s` at its epoch cap, converted to wall "
        "with the S pilot's wall-to-GPU ratio. An S run costs min(`epochs_trained` x S epoch "
        "wall, cap_S_proj_wall); a censored run (not a plateau stop, divergence included) costs "
        "cap_S_proj_wall; an S sweep point costs 0.25 x cap_S_proj_wall.",
        "g3",
    ),
    Reading(
        "RD-D2",
        "G-2",
        ("analysis/g3_cost.py",),
        "How are the SC-B and SC-C variants (a fraction of the SC-A epoch) scaled?",
        "Scale only the sample-dependent part, `per_step_s x spe(variant) + val_s + snap_s + "
        "ckpt_s` (steps per epoch 165 or 82), not the whole SC-A projection: validation is on "
        "the full val split at any fraction.",
        "g3",
    ),
    Reading(
        "RD-D3",
        "G-3",
        ("analysis/g3_cost.py",),
        "What does gate 3's test (i) count as pre-G3 reserve spend?",
        "(i) counts `spent_h(row1/) + spent_h(row2/) + spent_h(row3/)`; (ii) is (i) plus the "
        "projected sweeps and continuations (0 h) plus `spent_h(reserve/)` at G3.",
        "g3",
    ),
    Reading(
        "RD-D4",
        "G-4",
        ("analysis/g3_cost.py",),
        "How are budget rows 13 (evaluation) and 14 (snapshots) projected?",
        "Row 14 is 0 h: every projected epoch already contains its snapshot. Row 13 is per probed "
        "checkpoint (296 at L0, 260 at L1): extraction scaled from the CIFAR b1 smoke pair's "
        "`extract_s` by the cell's train-epoch time and split sizes, fits scaled from "
        "`probe_fits_s` by n_train/45,000, plus the attentive deltas and the audit.",
        "g3",
    ),
    Reading(
        "RD-D5",
        "G-5",
        ("runner/plan.py", "runner/grid.py"),
        "What is a cell's position (its seed identity) after a gate-3 swap?",
        "The 0-based row index in `results/cells.csv`, sorted by `cell_id` in byte order, over "
        "the full 26-row list after any swap and before any drop, stored in an explicit "
        "`position` column. `seed_cell_int` reads it for p2 to p7 and falls back to "
        "`GRID_CELLS_PRE_G3` before `cells.csv` exists.",
        "seed",
    ),
    Reading(
        "RD-D6",
        "G-6",
        ("analysis/p1.py",),
        "Which runs and which epochs does A14's late window (2,400 to 3,600 s) project from?",
        "A run qualifies iff one attempt's sum of `epoch_wall_s` is at least 2,400 s (a resumed "
        "run gets the thermal discount D). Its projected epoch is the median `epoch_wall_s` of "
        "the epochs wholly inside [2,400, 3,600) s of cumulative wall, with no further discount "
        "(an empty window takes the discount).",
        "g3",
    ),
    Reading(
        "RD-D7",
        "G-7",
        ("runner/p1.py",),
        "How is a swapped-in tabular alternate measured?",
        "The full P1 treatment: a timing run, the 5 shape combinations and an S pilot at its "
        "time cap (`row1/alt-timing`, about 1.5 GPU-h each), disclosed in amendment 1.",
        "g3",
    ),
    Reading(
        "RD-D8",
        "G-8",
        ("runner/budget.py",),
        "What is the granularity of the phase-gate projection, and how much ladder is proposed?",
        "One ratio per arm: the sum of measured `wall_s` over the sum planned, over completed "
        "grid finals only (sweeps use their arm's ratio, evaluation its own). Above 240 h propose "
        "the shortest ladder prefix reaching <= 240 h; after the full ladder, <= 300 h is "
        '"finish, disclose" and > 300 h is "stop; user rules".',
        "g3",
    ),
)
