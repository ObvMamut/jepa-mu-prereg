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
* **READINGS**: the frozen readings (rulings X0.2, X0.3; ``len(READINGS)`` counts them): the
  plan's 27, RD-B9, the tie rule at the thresholds (Task X10a), RD-B10, the decision tree's rows
  (Task 20 fix round 1), and RD-C6, the executors of ladder items 1 and 2 (Task X12). Each is a
  place where the frozen text admits two readings. Each is implemented as its one recommended
  reading, with no flag, no config key and no second code path, so the choice is visibly made
  before any grid data exist.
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
# RD-B9: |x - θ| <= TIE_EPS counts as x = θ; the prereg's inequality settles the tie
TIE_EPS = 1e-9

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
    """One frozen reading.

    ``gap`` is the digest letter and that digest's gap tag (``A G-A2``, ``B G1``, ``C G-1``,
    ``D G-1``): the tags repeat across digests, so each is unambiguous only with its letter.
    RD-B9 has no gap of its own (the Task 29 review found it); it names the digest B §6 test it
    amends, ``B T14``.
    """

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
        "A G-A2",
        ("eval/retrieval_audit.py",),
        "With index tie-breaks, exact collapse gives an observed MRR equal to every permuted MRR, "
        'so "below the 99.9th percentile" is False. Which comparison flags a cell?',
        "Keep the strict `<` and add a diagnostic. Every MRR, observed and null, is "
        "`math.fsum(1.0/ranks)/n` (correctly rounded, so every permutation of one multiset gives "
        "the same double; `np.mean` would silently break the diagnostic). Flagged = "
        '`mrr < np.percentile(null, 99.9, method="linear")`. `null_degenerate = '
        "bool(null.max() == null.min())` is recorded and labelled exploratory.",
        "interpretation",
    ),
    Reading(
        "RD-A3",
        "A G-A3",
        ("eval/rows.py", "analysis/benefit.py", "analysis/results_io.py"),
        "The prereg flags a cell degenerate iff its MRR is below the null's 99.9th percentile, "
        "but each cell (and each anchor backbone) has 3 Arm P runs, each with its own audit. How does one cell flag come from "
        "three run audits?",
        "Per run: `status=flagged_degenerate` on every row of that run's primary checkpoint "
        "(linear, kNN, attentive, retrieval); hfix rows stay `ok`, because the audit reads only "
        "the primary. Rows are immutable and the audit precedes the CPU stage, so no row is "
        "rewritten. Per cell: derived in the analysis, never stored; flagged iff at least 1 of "
        "the 3 runs is (the conservative reading of an interpretation-only flag), and k/3 is "
        "reported.",
        "interpretation",
    ),
    Reading(
        "RD-A4",
        "A G-A4",
        ("eval/retrieval_audit.py",),
        'The audit says "n = 2,048", but medprobe is the whole train split for StarLightCurves, '
        "Wafer and TwoPatterns (900 rows) and MelbournePedestrian (1,075). What is n?",
        "n = len(medprobe): the permutations run over n and the masks are built for n rows (4 "
        "batches of 256, the last of 132 at n = 900). It is the only reading that can be "
        "implemented, and it matters only if gate 3 substitutes an alternate.",
        "interpretation",
    ),
    Reading(
        "RD-A7",
        "A G-A7",
        ("eval/attentive.py",),
        "The attentive probe's internals are not fully specified. Which LayerNorm, attention "
        "parameterization, init and parameter count?",
        "One `nn.LayerNorm(d)` (affine, eps 1e-5) on the token set, feeding both keys and "
        "values; queries are not normalized. The `nn.MultiheadAttention(d, 4, bias=True)` "
        "parameterization. Init in this order from the probe's torch generator on the CPU: "
        "(1) queries plain `normal_(0, 0.02)`, not truncated; (2) `in_proj_weight` "
        "`xavier_uniform_`; (3) `out_proj.weight` `kaiming_uniform_(a=sqrt(5))`; (4) the head "
        "Linear by `_init_linear`. Biases start at 0 and the LN at 1/0, as in MHA's "
        "`_reset_parameters`; then move to the device. The reported count is every parameter, "
        "b_k included (its gradient is zero): 4d + 2d + (4d^2 + 4d) + (4dC + C), per cell, from "
        "84,771 to 367,204.",
        "interpretation",
    ),
    Reading(
        "RD-A8",
        "A G-A8",
        ("eval/stage.py", "eval/rows.py", "analysis/results_io.py"),
        'The spec says non-finite features are "probed like any other", but a NaN poisons batch '
        "norm and makes the argmax arbitrary. What does a checkpoint with non-finite features get?",
        "If any value in any split of the checkpoint's cache is non-finite: linear, kNN and "
        "attentive predict the train-majority class (ties to the smallest index), so each value "
        "is that class's share of test; retrieval files NaN and `flagged_degenerate`; the rows "
        "carry `note=nonfinite_features` and the counts go in `meta.json`. A BN+Linear probe on "
        "a constant representation converges to exactly this predictor, and it keeps the seed "
        "(a NaN would make the cell unresolvable). To be declared before P2.",
        "values",
    ),
    Reading(
        "RD-A9",
        "A G-A9",
        ("eval/retrieval_audit.py",),
        "How are the masked views pooled on B2 and B3, where the encoder also returns "
        "mask-filled positions?",
        "The mean over every position the encoder returns: the visible tokens for B1, all T for "
        "B2 and B3 (mask-filled ones included); `encode_pooled` with `visible_idx`, unchanged. "
        'It is the literal "global average pool / mean over tokens"; keeping only the visible '
        "outputs would add view-specific noise and make flags more likely. It affects the B2/B3 "
        "MRR scale and the flag only.",
        "interpretation",
    ),
    # ----- B: analysis (digest B; rulings section 2) -----
    Reading(
        "RD-B1",
        "B G1",
        ("analysis/stats.py", "analysis/confirm.py"),
        'In H2\'s "positives and negatives resampled separately", are the positives the cells '
        "with benefit > 0, or the cells predicted positive?",
        "True-class strata: the positives are the cells with benefit > 0 (the sentence's own "
        "positive class). TPR* and TNR* are then always defined, and a one-predicted-class "
        'domain gives BA* = 0.5 in every replicate, as the frozen rule "scored as filed: '
        'balanced accuracy 0.5, CI {0.5}" requires.',
        "verdict",
    ),
    Reading(
        "RD-B2",
        "B G2",
        (
            "analysis/stats.py",
            "analysis/confirm.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "The prereg pins the key, B and the replicate-outermost order, but not the order of the "
        "dataset, P-run, P-probe, S-run and S-probe draws inside a replicate, whether an unscored "
        "H2 domain consumes draws, or whether H4's slope and d share P-run indices. Which order?",
        "One `resample_cell(rng, cell)` for every cell, drawing in this order: "
        "`ip = integers(0,3,3)` (P runs), `jp = integers(0,3,(3,3))` (P probes), "
        "`iS = integers(0,5,5)` (S runs), `jS = integers(0,3,(5,3))` (S probes). "
        "Ids 2, 5, 6 and 7: in each replicate and each domain, draw `pick = integers(0,n_ds,n_ds)` "
        "over the datasets in byte order, then for each copy in pick order call `resample_cell` "
        "on its cells in b1, b2, b3 order. Id 4 (H3) draws no datasets and calls `resample_cell` "
        "on every grid cell, in domain order, then `cell_id` order. Id 3 (H2): in each "
        "replicate, every domain whose BA is defined (not excluded, both strata non-empty) "
        "draws, scored or not: the positives with `integers(0,n,n)`, then the negatives, each in "
        "`cell_id` order. Id 9 (anchor OK) draws `integers(0,3,3)`. H4 and H5: the slope, C6 and "
        "d reuse the same `ip`. Also report, with no extra randomness, the order-statistic band "
        "around each decisive bound (`order_band`): sorted indices [219, 281] at 2.5% and "
        '[941, 1059] at 10% (H5), for B = 10,000; flag "MC-fragile" (report only) when the '
        "threshold falls inside the band.",
        "verdict",
    ),
    Reading(
        "RD-B3",
        "B G3",
        ("analysis/stats.py",),
        'Does "with probe seeds nested" bind analysis ids 2 to 7, or only analysis 1? (04 §7.2 '
        "names only training seeds.)",
        "Two-stage resampling (training seeds, then probe seeds within them) in ids 2 to 7, as "
        "analysis 1 already does: the prereg outranks 04.",
        "verdict",
    ),
    Reading(
        "RD-B4",
        "B G4",
        (
            "analysis/benefit.py",
            "analysis/confirm.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "A cell with an incomplete seed set has no d as defined (n_P = 3 and n_S = 5 are pinned). "
        "Outside H2, what is it in rho_dom, rho_pooled, H3's balanced layout, H4, H5 and the "
        "global gate?",
        'Drop it from every rank statistic and report it as "incomplete", with its partial Δ '
        "and d. The weights count the cells used; in a replicate a dataset contributes its "
        "complete cells only, and an incomplete cell draws nothing. For H3, compute the mean "
        "squares without the cell and disclose it. In a bootstrap replicate each domain's "
        "weight is the number of complete cells that replicate resampled for it. "
        # R-T14b (Task 14 fix round 1): unbalanced H3 by Henderson's method III.
        "For H3 the grid without the cell is unbalanced. Its mean squares come from the "
        "least-squares additive fit d = m + α_b + β_c on the N cells used (Henderson's method "
        "III, 'fitting constants'): MS_B for backbones adjusted for datasets, MS_D for datasets "
        "adjusted for backbones, and MS_BC the residual on N − n_B − n_D + 1 df. The components "
        "solve that layout's expected mean squares: σ²_B = (MS_B − MS_BC)/k_B and σ²_D = "
        "(MS_D − MS_BC)/k_D, with k_B = (N − n_D)/(n_B − 1) and k_D = (N − n_B)/(n_D − 1); "
        "σ²_BC = MS_BC − v̄. On a full grid, k_B = n_D and k_D = n_B, which is the filed formula. "
        "With one cell missing from 3 × 8, k_B = 7.5 and k_D = 20/7. The cell is listed and "
        "disclosed.",
        "verdict",
    ),
    Reading(
        "RD-B5",
        "B G5",
        ("analysis/benefit.py", "analysis/secondary.py"),
        'H3\'s v-bar is "the mean within-cell seed variance of d". Which variance: Var*(d*), '
        "Var*(Δ*)/s^2_pooled, or an analytic one?",
        "v-bar = Var*(Δ*)/s^2_pooled (the audit-04 F-B4 form): the model's error term is the "
        "sampling noise of the cell mean, on the d scale, and Var*(d*) absorbs the denominator's "
        "heavy-tailed noise. File both `var_d_boot` and `var_delta_boot` in `benefit.csv`. Inside "
        "the B = 2,000 replicates, hold v-bar at its full-data value (the known error stratum).",
        "secondary",
    ),
    Reading(
        "RD-B6",
        "B G6",
        ("analysis/secondary.py",),
        "What is H3's overall verdict from its parts (a) and (b)?",
        'Pass iff (a) passes AND (b) matches in at least 2 of 3 domains (04:1284, "AND"). '
        "Falsified iff sigma^2_BC > sigma^2_B + sigma^2_D, OR (at least 2 domains mismatch AND H1 "
        "passes). Not estimable iff every component is <= 0 and (b) does not falsify. Not "
        "supported otherwise, mirroring H1 and H2. "
        # X0.3 (Task 14 fix round 1): the unfiled edge case, in the reading text.
        "H3b is undefined (meets neither clause) when a backbone has no usable cell in a domain.",
        "secondary",
    ),
    Reading(
        "RD-B7",
        "B G7",
        ("analysis/secondary.py", "analysis/scorecard.py"),
        "What is H4's overall verdict from its per-domain links?",
        "Pass iff L1 holds in all 3 domains AND, in every domain, the mediation inequality holds "
        'or is uninformative (|rho(mu, d)| < 0.1 "then holds automatically", pr:1042-1043). '
        "Localizing outcomes, per domain: L1 fails gives the scoping null; L1 holds and L2 fails "
        'gives the mechanism null. The "mu consistently beats the realized trajectory" flag '
        "follows B R22: it means every informative domain, with at least 2 informative domains. "
        "The tree rows (05:1320-1327) overlap: report every row whose condition holds. "
        # X0.3 (Task 14 fix round 1): the unfiled edge cases, in the reading text.
        "An L1/L2 link with ρ ≥ 0.4 but no defined replicate is undefined (meets neither hold "
        "nor fail). Mediation is undefined when ρ(μ, d) is NaN. The summary label is pass iff "
        "L1 holds in all 3 domains AND, in every domain, the mediation inequality holds or is "
        "uninformative, else scoping_null if L1 fails in any domain, else mechanism_null, else "
        "not_supported; `localizing` is reported in every case, including under pass. "
        # Task 14 fix round 2 (its round-1 concern 2).
        "Mediation is also undefined when ρ(slope, d) is NaN.",
        "secondary",
    ),
    Reading(
        "RD-B8",
        "B G8",
        ("analysis/robustness.py",),
        "How is the exploratory `frac_unstable_eq` reported (already pr §16.4 item 11)?",
        "The per-domain Spearman with d and the pooled 9/6/9 value, each with a CI from analysis "
        "id 7 in RD-B2's draw order. No threshold, no verdict, never promoted.",
        "secondary",
    ),
    Reading(
        "RD-B9",
        "B T14",
        (
            "analysis/stats.py",
            "analysis/confirm.py",
            "analysis/benefit.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "The prereg states every threshold as an exact inequality and says on which side a tie "
        "falls, but a statistic that ties a threshold exactly (a pooled ρ of 0, a Δρ of 0.10) "
        "can compute one ulp to the wrong side, and a Spearman with tied ranks is irrational, so "
        "exact arithmetic is not available. How does a computed statistic meet a threshold?",
        "Every decisive comparison of a real-valued statistic with a frozen threshold (H1–H5, the "
        "global gate, a cell's sign call) treats |x − θ| ≤ 1e-9 as x = θ, and the prereg's own "
        "inequality settles the tie (≥ and ≤ include it; > and < exclude it). The tolerance "
        "moves no threshold: it makes the computed verdict equal the exact-arithmetic one when a "
        "statistic ties a threshold exactly, which float rounding can otherwise break by one "
        "ulp. Integer counts compare exactly. Engineering pin; disclosed in the scorecard header.",
        "verdict",
    ),
    # Task 20 fix round 1 (R-T20b): the tree rows' conditions, read once, in the scorecard.
    Reading(
        "RD-B10",
        "B R28",
        ("analysis/scorecard.py",),
        '05:1320-1327 names the tree\'s rows by their outcomes ("L1 fails", "H5 fails", '
        '"Mixed", "interaction-dominated") but not the verdict fields each reads, and H5 has '
        "three verdicts where the rows name two. When does each row hold?",
        "The 05:1320–1327 tree rows hold as follows: row 1 iff some domain's L1 fails and anchor "
        "OK is true; row 2 iff some domain's H4 localizing call is mechanism_null; row 3 iff H1 "
        "and H2 pass and H5 passes; row 4 iff H1 and H2 pass and H5 does not pass (falsified or "
        "not supported), naming the control(s) that decided it; row 5 iff not both H1 and H2 "
        "pass (pr:1944); row 6 iff H3 is interaction-dominated. Rows are not exclusive and are "
        "listed in the table's order. Engineering reading; disclosed in the scorecard. "
        # Task 20 fix round 2 (N1, N2): which anchors anchor OK reads.
        "Anchor OK reads the anchors in the study: the b3 anchor with no rows counts as dropped "
        "(ladder item 1, 05:1330); an anchor with rows but missing its 3 slopes makes anchor OK "
        "not evaluable, so row 1 does not hold; a final scorecard without b1 rows is refused.",
        "interpretation",
    ),
    # ----- C: grid training (digest C) -----
    Reading(
        "RD-C1",
        "C G-1",
        (),
        "Which seed cell integer does a swapped-in dataset (sc35b, sc35c, sc11 or a tabular "
        "alternate) take?",
        "Digest C's ruling was slot-keyed: the variant inherits the replaced slot's position "
        "(`sc35b__b1` takes 23, the position of `sc35__b1`), `cells.csv` keeps the slot's "
        "`cell_id` and records the trained slug in `dataset`. Superseded: the controller ruled "
        "RD-D5 (the literal row index in `cells.csv`) over it, so RD-C1 has no implementation of "
        "its own.",
        "seed",
        superseded_by="RD-D5",
    ),
    Reading(
        "RD-C2",
        "C G-2",
        ("train/loop.py", "analysis/results_io.py", "eval/rows.py", "analysis/benefit.py"),
        "What is the H_fix row when seed 0 diverges after e_p (during the continuation) or "
        "before e_p (so it never continues), leaving no H_fix checkpoint?",
        "There is no `hfix.pt` (H_fix is defined as the epoch cap; a checkpoint at another epoch "
        "is a different quantity). The primary is unaffected: the frozen best weights are still "
        "the e* weights. The run stages exactly 6 `hfix` rows (linear test rows for probe seeds "
        '0 to 2 with `probe_lr=""`, plus knn10/20/200), each `value=""`, `stopped_by=diverged`, '
        "`note=hfix_diverged`, no val rows. That cell's Δ_fix is missing and reported (up to 26 "
        "checkpoints; a sensitivity row only).",
        "bookkeeping",
    ),
    Reading(
        "RD-C3",
        "C G-3",
        ("runner/sweep.py",),
        'cap_S is "GPU-seconds at the plateau stop". What does a seed whose primary stop is not '
        "a plateau (cap reached, or diverged) contribute?",
        "Its GPU-seconds at its primary stop decision: e_p if the plateau fired, the cap epoch "
        "if `epoch_cap`, the divergence epoch if `diverged` (`primary_gpu_s` in the summary; for "
        "seeds 1 and 2 it equals `RunOutcome.gpu_s`). The mean is still over 3 seeds (A32: the "
        "cell keeps its seed count).",
        "bookkeeping",
    ),
    Reading(
        "RD-C4",
        "C G-4",
        ("runner/sweep.py", "runner/grid.py"),
        "Do the sweep points' `lr` (lrA/B/C) and the anchor's 1e-3 go in the frozen layer or in a "
        'derived file (pr:2083 says "every field except `lr`")?',
        "In the frozen layer (`configs/runs/`). Derived files hold only values that appear "
        "mid-grid: the finals' winning `lr`, and `compute_cap_gpu_s` for S sweeps and S finals. "
        "A G3-known value in a ledger-hashed side file would be weaker evidence than the G3 "
        "manifest.",
        "bookkeeping",
    ),
    Reading(
        "RD-C5",
        "C G-5",
        ("runner/grid.py",),
        "What happens if a grid run OOMs at the micro-batch fixed at gate 3 (never changed "
        'mid-run, versus ED\'s "fallback at any OOM: b128")?',
        "Treat it as environmental (A09): re-execute with the same config, keeping `.failed.{n}`. "
        "If the OOM recurs, an amendment lowers that (cell, arm)'s micro-batch and re-runs the "
        "whole (cell, arm) set, sweep included, from step 0 (generator flag "
        "`--micro-batch-override CELL:ARM:N`, used only with an amendment number; the config "
        "carries it in the optional `run.amendment` field, so P1 bytes are unchanged). Lowering "
        "it for the failing seed only is rejected: seeds at different micro-batches are not one "
        "protocol.",
        "bookkeeping",
    ),
    # Task X12 (controller cross-task, R-X12): ladder items 1 and 2 get their executors.
    Reading(
        "RD-C6",
        "C G-15",
        ("analysis/results_io.py", "runner/grid.py", "runner/resolve.py"),
        "A phase gate can propose ladder items 1 (drop the P6 b3 anchor) and 2 (drop the "
        "attentive-probe deltas) of 05 section 5.6, but the grid is frozen. How is each carried "
        "out: which runs change, when is it refused, and how does a config say that a run fits "
        "no attentive probe?",
        "Each is an amendment-gated re-emit, as ladder item 3 is (C G-15): a numbered amendment "
        "N >= 2, the old bytes kept under `configs/runs/superseded/amendment-N/`, and amendment "
        "N's draft prereg manifest. Item 1 (`--ladder-drop-anchor-b3`) removes every "
        "`cifar100__b3` row from `p6a.csv`; its configs, the old queue and the old `MANIFEST-p6` "
        "are moved to the amendment's record, never deleted, and the live manifest pins b1 only. "
        "Item 1 is refused once any b3-anchor run has started (a run directory, or a retired "
        "`.failed.{n}`): RD-B10 reads a b3 anchor with no rows as dropped and one with rows but "
        "no slopes as not evaluable, so a partial drop is never made. Item 2 re-emits only the "
        "Arm P seed-0 finals not yet started, in the phases named "
        "(`--ladder-drop-attentive PHASE ...`), with `eval.attentive: false`; a started run "
        "keeps its config. "
        "`eval.attentive: false` is legal only on an Arm P seed-0 final, at amendment >= 2; "
        "absent means true (R1), so no P1 or G3 byte changes. With the bit false the run expects "
        "no attentive rows (`results_io.expected_rows`), the GPU stage fits no attentive probe "
        "and its `eval/primary.json` has no attentive block. The budget projection reads the "
        "activation from the configs and the queues, never a flag file, so a done item saves 0. "
        "One unfiled amendment N carries every ladder item one gate activates, in any order: N "
        "records each config and each per-phase manifest once, at its first change to it, never "
        "rewrites that record, and a later change under N starts from the live bytes; once N is "
        "filed, the next change needs N + 1.",
        "bookkeeping",
    ),
    # ----- D: gates and queues (digest D) -----
    Reading(
        "RD-D1",
        "D G-1",
        ("analysis/g3_cost.py",),
        'How does gate 3 project Arm S and cap_S from "Arm S from its measured plateau epoch": '
        "how a plateau epoch becomes GPU-h, what cap_S is before any P final exists, how b2/b3 S "
        "runs project (the pilot is b1 only), and how a wall projection meets a GPU-s cap?",
        "cap_S_proj is the P run's projected `cuda_gpu_s` at its epoch cap (conservative: the "
        "real cap_S uses plateau GPU-s, which are <= that), converted to wall with the S pilot's "
        "sum of `epoch_wall_s` / sum of `gpu_s_epoch`; for an RD-D2 subsample variant (SC-B, "
        "SC-C) that ratio is rescaled to the variant, ratio_v = ratio_pilot x (epoch_wall(v, b1, "
        "sup) / epoch_wall(sc35, b1, sup)) / (spe_v / spe_sc35), from the P1 sup shape rows, "
        "because validation does not shrink with the subsample (RD-D2). An S run costs "
        "min(`epochs_trained` x S_epoch_wall(dataset, family)/D, cap_S_proj_wall), with the stop "
        "epoch because that is what a run pays, D the thermal discount, and the b2/b3 S epochs "
        "taken from the shape pass. A censored run (`stopped_by` not `plateau`, divergence "
        "included) costs cap_S_proj_wall; an S sweep point costs 0.25 x cap_S_proj_wall. Every "
        "S final and every S sweep point also pays one per-child `launch_s` (R-T18c/R-T18e, the "
        "mean, as measured), on top of these costs.",
        "g3",
    ),
    Reading(
        "RD-D2",
        "D G-2",
        ("analysis/g3_cost.py",),
        "How are the SC-B and SC-C variants (0.5 and 0.25 of the SC-A epoch) projected: scale the "
        "whole SC-A projection, or only part of it?",
        "Scale only the sample-dependent part: `per_step_s x spe(variant) + val_s + snap_s + "
        "ckpt_s` from `shape_rate`'s decomposition, with spe 165 (SC-B) or 82 (SC-C). Validation "
        "is on the full val split at any fraction (pr:2279), and the variants share sc35's "
        "tokenization, so the per-step rate and micro-batch carry over.",
        "g3",
    ),
    Reading(
        "RD-D3",
        "D G-3",
        ("analysis/g3_cost.py",),
        "What does gate 3's test (i) count as pre-G3 reserve spend (C-2)?",
        "(i) counts `spent_h(row1/) + spent_h(row2/) + spent_h(row3/)`; (ii) = (i) + projected "
        "sweeps + continuations (0 h) + `spent_h(reserve/)` at G3. This meets both of "
        "pr:2309-2310's stated aims.",
        "g3",
    ),
    Reading(
        "RD-D4",
        "D G-4",
        ("analysis/g3_cost.py",),
        "How are budget rows 13 (evaluation) and 14 (snapshots) projected?",
        "Row 14 is 0 h, with the reason recorded: every projected epoch already contains a "
        "snapshot (analysis/p1.py:55-65), so a separate 3.0 h double-counts. Row 13 is per "
        "probed checkpoint (296 at L0, 260 at L1): extraction = `extract_s` / the CIFAR b1 jepa "
        "projected full-protocol epoch s x that cell's Arm P projected full-protocol epoch s x "
        "(n_train + n_val + n_test)/n_train, plus `load_s` (encoder build, checkpoint load and "
        "device move; the R16 median, as measured); fits = `probe_fits_s` x n_train/45,000; plus "
        "the attentive deltas (A44, 1.5-3.5 h, priced at the 2.5 h midpoint, 1/24 on each grid "
        "cell's P seed-0 primary), the audit (digest A, 0.05 h over the 78 P runs) and one "
        "`launch_s` (R-T18c/R-T18e, the mean, as measured) per Arm R child, 3 per grid cell. "
        "Charged row 13 is the GPU stage only (X1): extraction, `load_s`, the audit views, the "
        "attentive fits and the Arm R launches; the linear and kNN fits run in the uncharged CPU "
        "stage and are reported, never charged.",
        "g3",
    ),
    Reading(
        "RD-D5",
        "D G-5",
        ("runner/plan.py", "runner/grid.py"),
        "What is a cell's position (its seed identity) after a gate-3 swap (§16.4 item 16): "
        "re-sort the list, or inherit the replaced slot's position?",
        "The literal row index (0-based) in `results/cells.csv`, sorted by `cell_id` in byte "
        "order, over the full 26-row list after any swap and before any drop, stored in an "
        "explicit `position` column (pr:2071-2075). `seed_cell_int` reads it for p2 to p7 and "
        "falls back to `GRID_CELLS_PRE_G3` when no `cells.csv` exists. Free to change before "
        "P2, impossible after: every grid seed stream depends on it.",
        "seed",
    ),
    Reading(
        "RD-D6",
        "D G-6",
        ("analysis/p1.py",),
        "Which runs and which epochs does A14's late window (2,400 to 3,600 s) project from?",
        "A run qualifies iff one attempt's sum of `epoch_wall_s` is >= 2,400 s (a resume resets "
        "the thermal clock, so a resumed run gets the discount / D). Its projected epoch is the "
        "median `epoch_wall_s` of the epochs wholly inside [2,400, 3,600) s of cumulative wall, "
        "with no further / D (an empty window takes the / D). It applies to any rate source that "
        "long: the sc35 B1 timing run (about 83 min) and the smoke pair (the anchor b1 rate), "
        "never the 2-min shape runs.",
        "g3",
    ),
    Reading(
        "RD-D7",
        "D G-7",
        ("runner/p1.py",),
        "How is a swapped-in tabular alternate measured, given the prereg gives it a timing run "
        "plus R-g's pass and no S pilot (pr:2230-2234)?",
        "The full P1 treatment: a timing run, the 5 shape combinations and an S pilot at its "
        "time cap (`row1/alt-timing`, about 1.5 GPU-h each), disclosed in amendment 1. Without "
        "a pilot the only conservative projection is 100% cap_S (about +20 h for that slot), "
        "which would make the alternate the costliest slot and let L1 drop the very row the "
        "swap added.",
        "g3",
    ),
    Reading(
        "RD-D8",
        "D G-8",
        ("runner/budget.py",),
        "What is the granularity of the phase-gate projection (measured-rate / planned-rate), "
        "and how much ladder is proposed (05:1143-1144)?",
        "One ratio per arm: the sum of measured `wall_s` over the sum planned, over completed "
        "grid finals only (sweeps use their arm's ratio, evaluation its own); planned values "
        "from `cells.csv`'s `planned_gpu_h_P/S` plus the remaining sweeps and phase smokes. "
        "Arm P's ratio is split by continuation, measured and projected alike: the continuing "
        "ratio (finals run with `hfix: true`) and the non-continuing ratio. Each remaining Arm P "
        "final is projected at the continuing ratio while it continues, the non-continuing "
        "ratio otherwise, so an executed item 3 removes exactly the saving it was priced at. "
        "Above 240 h propose the shortest ladder prefix reaching <= 240 h; after the full "
        'ladder, <= 300 h is "finish, disclose" and > 300 h is "stop; user rules". Item 3\'s '
        "saving = remaining seed-0 P planned x (continuing ratio - non-continuing ratio).",
        "g3",
    ),
)
