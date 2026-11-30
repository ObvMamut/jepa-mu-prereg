# S-report — pre-committed Results template

**Status: DONE_WITH_CONCERNS.**

**Produced:** `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/drafts/results-template.md`
(new, not committed, not `git add`-ed).

**Counts.**
- 54 sentence templates: 34 verdict-state templates and 20 fixed per-item or descriptive
  templates.
- 28 labelled conditional clauses and 21 unlabelled `[if …]` clauses.
- 11 code ↔ prereg/spec discrepancies:
  - 4 direct (A1–A4);
  - 3 where the code follows an amendment-1 frozen reading that departs from prereg-v1's text
    (B1–B3);
  - 4 where the code's flat tree differs from the sequential tree in ED §9, outline §4 and
    RQ §5 (C1–C4).

  6 of the 11 leave a sentence open (marked UNRESOLVED in the template): A1, B3, C1, C2, C3
  and C4.

**What was read.** The code at main `5b64eab`:
- `analysis/{scorecard,confirm,secondary,robustness,benefit,frozen,results_io,gate_blocks}.py`
  and `utils/log.py`.

The binding and design texts:
- prereg §5, §8 and §10;
- amendment 1;
- RQ §4–§5;
- 04 §7 and 05 §8.1;
- ED §9;
- 02-training's budget-censored paragraph.

The drafts at paper-drafts HEAD `21f7908`: `outline.md`, `threats-to-validity.md` and
`methods.md`. `figures.md` on `paper/figures` at `08a14b2`.

**Not read:** `results/interim/`, any value of `results/results.csv`, any benefit, Spearman or
sign.

**Checks run.**
- A script (`scratchpad/s-work/cmp_readings.py`) compared `frozen.READINGS` with the readings
  section of amendment 1. Its output was "frozen count 30 amend count 30" and no differences:
  the 30 readings are verbatim identical.
- Every file:line below was re-read with `sed -n` after the template was written.

**Not done:**
- no tests run (none apply to a docs file);
- the mermaid block was not rendered;
- the full-precision read snippet in template §0.4 was **not executed**. It needs the final
  inputs, and running it now would mean reading live results.

---

## 1. Verdict-state inventory, in code decision order

All comparisons go through the RD-B9 tie helpers (`stats.at_least/above/at_most/below`,
stats.py:117-132). Counts compare exactly.

### H1 (confirmatory)

`confirm.py:137`:
`H1Verdict = Literal["pass", "falsified", "not_supported"]`.

`_h1_verdict` (confirm.py:288-304) checks, in order:

| # | State | Condition | Line |
|---|---|---|---|
| 1 | not_supported | `rho_pooled` is NaN (no defined domain) | 295-296 |
| 2 | pass | n_high ≥ 2 (ρ_dom ≥ 0.5) **and** lower > 0 | 298-300 |
| 3 | falsified | lower ≤ 0 **or** n_low ≥ 2 (ρ_dom ≤ 0) | 301-303 |
| 4 | not_supported | otherwise | 304 |

Template IDs T-H1-0 … T-H1-3. A NaN lower bound meets neither 2 nor 3.

### H2 (confirmatory)

`confirm.py:138`:
`H2Verdict = Literal["underpowered", "falsified", "pass", "not_supported"]`.

Domain status is set before the verdict (confirm.py:427-451):

| # | Status | Condition | Line |
|---|---|---|---|
| 1 | — | a domain with no grid cell is skipped (printed "no cell") | 429-430 |
| 2 | excluded `one_sided` | filed predictions over all grid cells are one class | 434-436 |
| 3 | excluded `edge` | the resolvable cells' true signs are one class, or none is resolvable | 438-440 |
| 4 | scored | not excluded and n_res ≥ 6 | 451 |
| 5 | not scored (< 6 resolvable) | otherwise | scorecard.py printing |

`_h2_verdict` (confirm.py:398-409):

| # | State | Condition | Line |
|---|---|---|---|
| 1 | underpowered | n_resolvable < 12 **or** fewer than 2 scored | 403-404 |
| 2 | falsified | ≥ 2 scored domains with ci.lo ≤ 0.5 | 405-406 |
| 3 | pass | every scored BA ≥ 0.75 | 407-408 |
| 4 | not_supported | otherwise | 409 |

This order matches prereg pr:986-993. Template IDs T-H2-1 … T-H2-4, plus status templates
T-H2-s1 … s4.

### H3 (secondary)

`secondary.py:190`:
`H3Verdict = Literal["pass", "falsified", "not_estimable", "not_supported"]`.

`_h3_verdict` (secondary.py:482-501):

| # | State | Condition | Line |
|---|---|---|---|
| 1 | falsified | interaction_dominated (σ²_BC > σ²_B + σ²_D on the zeroed components, 475-479) **or** (mismatches ≥ 2 **and** H1 pass) | 494-495 |
| 2 | not_estimable | every component 0 (`_shares` is None) | 496-498 |
| 3 | pass | share ≥ 0.60 **and** matches ≥ 2 | 499-500 |
| 4 | not_supported | otherwise | 501 |

The order states come from `_backbone_order` (448-472): `Order = Literal["match", "mismatch",
"undefined"]` (195). A tie counts as a mismatch, and a missing backbone makes the order
undefined. Template IDs T-H3-1 … T-H3-4.

### H4 (secondary, localizing)

The types are at secondary.py:191-194:
- `H4Verdict = Literal["pass", "scoping_null", "mechanism_null", "not_supported"]`;
- `Link = Literal["holds", "fails", "indeterminate", "undefined"]`;
- `Mediation = Literal["holds", "fails", "uninformative", "undefined"]`;
- `Localizing = Literal["scoping_null", "mechanism_null"]`.

`_link` (707-721) checks, in order:
1. ρ NaN → undefined;
2. ρ < 0.4 → fails;
3. lo NaN → undefined;
4. lo ≤ 0 → fails;
5. ρ ≥ 0.7 → holds;
6. otherwise → indeterminate.

`_mediation` (724-734) checks, in order:
1. ρ(μ, d) NaN → undefined;
2. |ρ(μ, d)| < 0.1 → uninformative;
3. ρ(slope, d) NaN → undefined;
4. |ρ(slope, d)| ≥ |ρ(μ, d)| − 0.1 → holds;
5. otherwise → fails.

Per-domain `localizing` (769-776):
- scoping_null if L1 fails;
- else mechanism_null if L1 holds and L2 fails;
- else None.

The verdict (786-796):

| # | State | Condition |
|---|---|---|
| 1 | pass | all three L1 hold **and** mediation ∈ {holds, uninformative} in all three. L2 is not read |
| 2 | scoping_null | any domain |
| 3 | mechanism_null | any domain |
| 4 | not_supported | otherwise |

`mu_beats_trajectory` (777-778) holds when at least 2 domains are informative and mediation fails
in all of them. Template IDs T-H4-1 … T-H4-4, plus the per-domain template T-H4-d.

### Anchor OK (tree qualifier)

scorecard.py:497-522, with `secondary.anchor_ok` at 830-860:

| # | State | Condition |
|---|---|---|
| 1 | refused | no b1-anchor rows: `ValueError`, the scorecard exits |
| 2 | None, "not evaluable" | an anchor has rows but lacks 3 slopes. If the b3 anchor has no rows, it is noted as `ANCHOR_B3_DROPPED` (scorecard.py:148) and b1 decides alone |
| 3 | ok = True | every anchor's CI lower bound > 0 (858) |
| 4 | ok = False | otherwise |

Template IDs T-A-1 … T-A-3. State 1 is a stop condition.

### H5 (secondary)

`robustness.py:153`:
`Verdict = Literal["pass", "falsified", "not_supported"]`.

The verdict (440-445):

| # | State | Condition |
|---|---|---|
| 1 | falsified | some control's bound ≤ 0 (`_falsifies`, 296-298) |
| 2 | pass | every control clears: Δρ̂ ≥ 0.10 **and** bound > 0 (`_clears`, 301-304) |
| 3 | not_supported | otherwise. A NaN comparison meets neither 1 nor 2 |

The controls are C1–C5 (columns at 139-147) and C6 (148). `deciding_controls` (457-465) gives:
- for falsified, the falsifiers;
- for not_supported, the controls that did not clear;
- for pass, none.

Template IDs T-H5-1 … T-H5-3, plus the per-control template T-H5-c.

### Global gate and frac_eq (secondary/exploratory; no hypothesis verdict)

`global_gate` (robustness.py:487-519): `passed = at_least(ρ_global, 0.7)` (514). R̂ is None
when no split survives. `flagged` is set when |ρ_dis| > 1. Template IDs T-GG-1 (passed),
T-GG-2 (below), T-GG-3 (ρ undefined).

`frac_eq` (FracEq, 184-191) has no verdict. Template T-FE-1.

### Benefit grid / G10

`benefit.py:112`: `Label = Literal["ok", "incomplete", "unresolvable"]`.

| Label | Assigned at |
|---|---|
| incomplete | 495 |
| ok / unresolvable | 522 |

Resolvability is `hybrid_interval`'s strict exclusion of 0 (368-397). The G10 case: s_pooled = 0
gives d = ±inf, or 0 at Δ = 0. Such a cell is listed in `h3.degenerate`, left out of v̄ and of
H3's mean squares, and kept in the ranks (secondary.py:48-57).

The audit flag is `cell_flagged_k` (325-339), 0..3 Arm P primaries; RD-A3. The variance trigger
is `gate_blocks.SD_REVIEW_PTS = 4.0` (88), strict `>` (556), and exists at gate level only.

Template IDs T-G-1 … T-G-10.

### Tree

`tree_paths` (scorecard.py:548-562), rows 1-6 at 553-560. Exactly one of rows 3, 4 and 5 always
holds, so "(no row holds)" (scorecard.py:734-735) is unreachable. Template IDs T-TR-1, T-TR-1n
(the scoping-without-anchor note, scorecard.py:748-754) and T-TR-2 … T-TR-6. The abstract
sentence is T-AB-1 / T-AB-2 (pr:1943-1944; 04 §7.7).

---

## 2. Code ↔ prereg / spec discrepancies (11)

No side is taken on any item. Each item that leaves a sentence open needs a ledger ruling
**before P7**.

### A. Code against the binding text, directly

**A1 — The budget-censored flag is promised but never computed. Medium.** The template marks it
UNRESOLVED.

- **Prereg:** §10.7, pr:2031-2032: "the stop reason is logged, and a cell where every S seed
  hits the cap is flagged as budget-censored".
- **Spec:** 02-training.md:483-486: "flagged in the analysis export".
- **Code:** no analysis module computes the flag. `grid.csv`'s `GRID_COLUMNS` (benefit.py:792-807)
  leaves out `stopped_by`, although `results.csv` carries it (results_io.py:160-191, values at
  199-208). The flag cannot be re-derived from the exports.
- **Also unstated:** whether `hard_ceiling` counts as "the cap", or only `compute_cap`.
- **Effect:** no verdict effect. A promised disclosure is missing. T-G-8 cannot be filled.

**A2 — The realized unstable-mode count and its secondaries are promised as "reported" but are
neither computed nor exported. Low.**

- **Prereg:** §10.5, pr:1835-1839: the per-cell realized count (κ = 1, t = epoch 5) and the
  "pre-listed secondaries κ = 2 and t = epoch 2 are reported and never promoted".
- **Code:** the scorecard has no section for them, and `PREDICTOR_COLUMNS` (scorecard.py:160-171)
  has no column. `results_io` has `realized_unstable_count` (160-191) as a run-level field
  only.
- **Effect:** no template sentence exists. Adding one after P7 would be a deviation.

**A3 — The H1 pass clause has an "estimate > 0" condition that the code does not check. Low.**

- **Prereg:** §5 H1, pr:732-734 (and RQ §4, research-question.md:205-207): "pooled … estimate
  > 0 with 95% bootstrap CI excluding 0". pr:756-758 glosses it as "> 0 with its 95% CI
  excluding 0, that is, a lower bound > 0".
- **Code:** confirm.py:299 checks only `above(lower, 0)`.
- **Effect:** the two readings differ only if the percentile lower bound > 0 ≥ ρ_pooled. That is
  possible in principle with a skewed bootstrap distribution, but unlikely. Template guard
  G-H1-1 stops the fill in that case.

**A4 — The order of the H2 exclusion reasons differs. Low, verdict-neutral.**

- **Code:** confirm.py:434-440 checks one-sided before the edge rule.
- **Spec:** 04 §7.3 items 1-2 (04-evaluation.md:1050-1060) apply "the existing rules first and
  unchanged" (the edge rule), then one-sided.
- **Prereg:** the §5 H2 computed list numbers the edge rule 3 and one-sided 4 (pr:972-983).
- **Effect:** both exclude the domain, so the verdict is unchanged. Only the printed
  `excluded (…)` reason can differ, when both apply. Amendment 1 records "one-class domains:
  none", so this cannot fire on the frozen grid.

### B. The code follows an amendment-1 reading that departs from prereg-v1's text

These are frozen readings and must be disclosed. They are not open questions.

**B1 — H3 checks falsified before not_estimable.**

- **Code:** secondary.py:494-498, as RD-B6 (amendment 1) reads it.
- **Prereg:** §5 H3, pr:1049-1050 and 1063-1064: "If all three components are ≤ 0, H3 is 'not
  estimable'", unconditionally.
- **Effect:** with every component ≤ 0, two H3b mismatches and H1 passing, the code gives
  `falsified`. The prereg-v1 text gives `not_estimable`. The interaction clause cannot fire on
  all-zero components, so only the ordering clause leads there.

**B2 — H4 "pass" does not read L2.**

- **Code:** secondary.py:787-790, as RD-B7 reads it.
- **Prereg:** §5 H4 falsification, pr:1075-1080, lists "L1 holds and L2 fails" as a falsifier.
- **Effect:** H4 can pass while one domain is a mechanism-level null, and tree row 2 then holds
  as well. Template T-H4-1 carries a disclosure clause.

**B3 — Tree row 4 ("honest demotion") fires for any H5 ≠ pass.** This is the most consequential
item. UNRESOLVED.

- **Code:** scorecard.py:558 fires on `h12 and h5.verdict != "pass"`. That covers falsified
  through any of C1–C6, and not_supported through any margin shortfall. The printed label
  (scorecard.py:203; 05:1325) reads "H1+H2 pass, H5 fails (1-epoch diagnostic ties μ)".
- **Binding texts:** each is C6-specific.
  - prereg §5 H5, pr:1111-1114: "one-epoch-diagnostic parity kills the 'before any training'
    headline — the paper then leads with the mediator chain";
  - ED §9 (experiment-design.md:578): "μ beats the 1-epoch diagnostic?";
  - outline B2 (outline:177).
- **Effect:**
  - If μ fails only against, say, C1 (dataset size), the scorecard prints a label that is
    false.
  - No pre-registered framing exists for "H5 fails on C1–C5 only".
  - No pre-registered framing exists for "H5 not supported because C6 falls short of the
    margin without tying".

  RD-B10 is a frozen reading of 05 §8.1's row conditions, but the label's parenthetical and the
  reframe in the prereg text were not reconciled with it.

### C. Flat tree (05 §8.1, code) against the sequential tree (ED §9 / outline §4 / RQ §5)

These are framing items. Each leaves an outline branch claim without a reachable state, or a
reachable state without a branch.

**C1 — Full positive without L1 and L2.**

- **Code:** row 3 (scorecard.py:557) is H1 ∧ H2 ∧ H5 pass. It does not read L1 or L2.
- **Texts:**
  - outline B1's heading (outline:166) is "(L1+L2 hold, H1+H2 pass, H5 passes)";
  - ED §9's mermaid tree (experiment-design.md:566-591) reaches the H1+H2 node only through
    L1 and L2;
  - ED §9's H5 node tests C6 alone, while the code's H5 tests all six controls.
- **Effect:** row 3 can co-occur with row 1 or row 2, and B1's heading would then be false.

**C2 — Mechanism-level null in one domain.**

- **Code:** row 2 (scorecard.py:556) fires when any domain is mechanism_null.
- **Outline:** B4 (outline:204) is "(L1 holds everywhere, L2 fails)".
- **Effect:** a mechanism null in one domain while L1 fails or is indeterminate elsewhere has no
  outline branch.

**C3 — "H1 holds, H5 fails" is unreachable as named.**

- **RQ:** the §5 table (research-question.md:413) names this case "H1 holds, H5 fails (1-epoch
  ties μ)".
- **Code:** row 4 needs H1 **and** H2 to pass (scorecard.py:558). With H1 passing and H2 failing,
  only row 5 holds ("mixed", 559).

**C4 — What anchor OK shows.**

- **Rules out code fault:**
  - the scorecard docstring (scorecard.py:53-56): "Without anchor OK a failing L1 could be the
    code's fault, which is exactly what the anchor cells exist to rule out";
  - ED §9 (experiment-design.md:574): "anchor cell proves our code is sound";
  - RQ §5 (research-question.md:414): "anchor cell proves it is the domain, not our code".
- **Does not:**
  - outline B3 (outline:193-200): "The CIFAR-100 anchor does **not** show that the failure lies
    in the domain rather than in our implementation";
  - Methods §4.2.7;
  - `figures.md` F5/F8.
- **Effect:** the paper's sentence for tree row 1 and for anchor OK is unwritten until this is
  ruled on. The prereg itself (pr:1045, 1096-1098) defines anchor OK as a qualifier, without
  this rationale.

---

## 3. Fields the paper needs that the scorecard computes but does not export

"Printed" means the value appears in `scorecard.md` but in no CSV. "Internal" means the value is
computed but neither printed nor exported.

| Field | Where it is computed | Status | Needed for |
|---|---|---|---|
| H1 n_high / n_low, and which falsifier clause fired | confirm.py:298, 301 | internal | T-H1-2 clause choice, T-H1-3 (derived ◆ in template §1.2) |
| H2 per-domain resolvable count n_res | confirm.py:433 | internal; re-derived in the printed "Resolvable: …" line (scorecard.py:996-1014) | T-G-2, T-H2-s3 |
| H2 number of falsifying scored domains; which underpowered trigger fired | confirm.py:403-406 | internal | T-H2-1 / T-H2-2 clauses |
| H2 "scored as filed" (one predicted class over a scored domain's resolvable cells) | prereg rule only (pr:979-983) | **not computed or flagged anywhere** | C-H2-b (derived from the printed sign table) |
| H3 mean squares | `H3Result.mean_squares` (secondary.py:218) | internal, **not printed** | Appendix C (optional) |
| H3 match / mismatch counts | secondary.py:491-492 | internal; derivable from the printed H3b table | T-H3-1(b), T-H3-3, T-H3-4 |
| H4 MC band values (only `mc_fragile` booleans are kept) | secondary.py:295, 815-817 | not stored | C-H4-b (wording avoids band values) |
| H4 per-seed early-rank slopes | logs → `predictors.csv` has `early_rank_slope` (mean only) | partial | F5, anchor C-A-a |
| H4 informative-domain count | secondary.py:777 | internal | C-H4-a |
| H5 ρ_pooled(μ) and ρ_pooled(c) per comparison | robustness.py:286-288 | internal, not stored in `H5Result` | F7 annotation; T-H5 sentences cite only Δρ̂ |
| `deciding_controls` | robustness.py:457-465 | printed **only** under tree row 4 (scorecard.py:737-747) | T-H5-1, T-H5-3 (derived ◆) |
| Global gate r̄ and the 30 split correlations | robustness.py:500-509 | internal | Appendix C |
| Per-cell arm means mean_P / mean_S | not in `CellBenefit` or `benefit.csv` (benefit.py:126-153, 755-790) | internal; the figures recompute them | F2, F2b |
| kNN ρ per (domain, k); attentive per-domain Δ with n_params | `benefit.knn_rho`, `benefit.attentive_delta` (713) | printed only (scorecard.py:1076-1123) | T-CX-1, T-CX-2 |
| every `mc_fragile` flag and band (H1, H2, H5, anchor) | the result dataclasses | printed only | C-H1-d, C-H2-a, C-H5-e, C-A-b |
| anchor CIs, and per-seed slopes behind them | secondary.py:846-859 | CIs printed only; slopes not stored | T-A-2, T-A-3, F8 |
| `tree_paths`, `anchor_notes` | scorecard.py:548-562, 497-522 | printed only | §9 templates |
| seed-SD > 4 pts review flag | gate_blocks.py:88, 552-557 | gate-level only; not in the scorecard | T-G-7 (derived from `benefit.csv` s_p/s_s) |
| budget-censored flag | — | **not computed** (A1) | T-G-8 |
| realized unstable-mode count (κ = 1, epoch 5) and its κ = 2 / epoch-2 secondaries | — | **not computed** (A2) | prereg §10.5 disclosure |
| Δ_fix against Δ comparison | — | no pre-registered statistic; only per-cell values exist | T-G-9 (values only) |

---

## 4. Concerns for the controller

1. **B3 needs a ruling before P7.** It is the item most likely to put a false sentence in the
   paper. On the "honest demotion" path, the printed tree label says the 1-epoch diagnostic ties
   μ, whatever control actually decided.
2. **C4 (what anchor OK shows) conflicts between the drafts and the design docs.** The outline
   and Methods already took one side, and ED §9 and RQ §5 the other. Whoever owns the outline
   should log which one stands.
3. **A1 is a promised disclosure with no code path.** If it should be computed, adding
   `stopped_by` to an export (or a scorecard section) changes analysis code. That code is under
   the P4 HEAD-freeze, so the timing is the controller's call.
4. **The template relies on "◆" fields.** These are values that a filler must count from printed
   tables, because the scorecard does not export them. They are mechanical, but each is a small
   chance of error. Exporting them, especially `deciding_controls`, H1 n_high/n_low and H2 n_res,
   would make the fill fully mechanical.
5. The template is pinned to `5b64eab`. Any later change to the six analysis modules requires
   re-verifying template §1 (stop condition §0.6).
