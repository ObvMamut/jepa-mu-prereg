# Draft — §5 Results, as a pre-committed template (fill, never reword)

**Status.** Written 2026-11-30, while P4 runs, before any hypothesis has been evaluated. No
result was read to write it: not `results/results.csv`, not `results/interim/`, not any benefit,
correlation or sign. Every sentence below is a *template*. Its wording is fixed now, and only
the `{{fields}}` are filled once the final scorecard exists (after P7).

**What it was written against.** The verdict logic as implemented on branch `fix/analysis-prereg`
at `456537e`, the analysis code that merges into `main` after the P4 gate and so is the code the
final scorecard runs: `src/jepa_mu/analysis/scorecard.py`, `confirm.py` (H1, H2), `secondary.py`
(H3, H4, anchor OK), `robustness.py` (H5, global gate, `frac_unstable_eq`), `benefit.py`
(per-cell benefit, the exports) and `frozen.py` (thresholds, `READINGS`). The template was first
written against `main` `5b64eab`. Of these files, `robustness.py`, `benefit.py` and `frozen.py`
are unchanged since then. Every `file:line` below is that of `456537e` (§0.9 maps each moved one
to `02175a0`), except the few that §0.8 marks "at `5b64eab`", which record what the code did when
a discrepancy was found, and those marked "at `02175a0`" (in §0.2 and §0.9), which cite code that
D11 added after `456537e`. The binding texts are
`prereg/preregistration.md` §5, §8, §10 and `prereg/amendment-1-g3-grid-freeze.md` (whose 30
frozen readings are byte-identical to `frozen.READINGS`; checked 2026-11-30). The figure IDs are
those of `docs/paper/figures.md` on branch `paper/figures` (commit `08a14b2`), and the section
numbers follow `docs/paper/outline.md` §3.1: grid → H1 → H2 → H4 → H3 → H5.

**Where the template does not settle something.** Some places in the code and the
pre-registration disagree, or a pre-registered branch claim has no sentence for a reachable
outcome. Those places are marked **UNRESOLVED (Xn)**, where Xn is an item of the register in
§0.8. The first draft did not choose between the texts. Each UNRESOLVED marker needs a ruling,
recorded in the gate ledger, **before P7**. After P7, a ruling could see the outcome. A place
marked **See D: Xn** is a known discrepancy that does not leave a sentence open: the code follows
a frozen amendment-1 reading, or the discrepancy cannot change a verdict. It is disclosed, not
ruled on.

**Revised 2026-11-30 (wave 3, framing pass), before any result.** The reviser read no interim
report and no result value. The changes:

- **Five markers resolved.** UNRESOLVED B3 and C1–C4 are resolved by the controller's wave-3
  rulings (B3, C4; provisional) and by the framings of `docs/paper/branch-map-v2.md`, which are
  derived from the same code. Each ruling must still be entered in the gate ledger before P7
  (§11). A1 stays UNRESOLVED.
- **Statistics named apart (r2 W2).** |U| for H1, H4 and H5; f for H2; T_b for H3b.
- **H1's pass wording follows ruling A3**, and the dimension fact is attached to it (C-H1-h).
- **Condition labels are typeset as `*[if …]* —`.** The old `[if …]:` form at the start of a list
  item is a link-reference definition in Markdown, so pandoc silently dropped those lines.
- **The §9 tree table points at the framings.**

**Revised again 2026-11-30 (task A4), still before any result.** The reviser read no interim
report and no result value. The changes:

- **Synced with the analysis code at `456537e`** (task reports X102 and X103; §0.8 names the
  commit that closed each item). Every label and field quoted here now matches that code:
  - H1 passes only if the pooled estimate is above 0 **and** its CI lower bound is above 0 (A3);
  - H2 checks the edge rule before the one-sided exclusion (A4), and prints a one-sided domain as
    "untestable after G3";
  - H4's mediation is `undefined` when either correlation is undefined, and that is tested before
    the 0.1 cut (RD-B7);
  - tree row 4's printed label names the controls that decided H5 (B3);
  - the budget-censored flag exists, three-valued per cell (A1, I1). `budget_censored_cap` is the
    flag, and `budget_censored_cap_or_ceiling` is printed beside it as a disclosure;
  - the realized counts κ = 1 at t = 5, κ = 2 at t = 5 and κ = 1 at t = 2 are reported; κ = 2 at
    t = 2 is computed but never reported (A2, N4);
  - the scorecard's header discloses four as-implemented rules (#29, #33, #56, N4).

  No marker is UNRESOLVED any more. T-G-8 can now be filled, and T-RC-1 and T-AI-1 are new.
- **The investigator's pre-result rulings** (`pre-result-rulings-2026-11-30.md`). Under B1 with
  the chain held, the held-out confirmation runs before any gauge is claimed. T-HO-1 (it passes:
  the gauge, with the dimension sentence) and T-HO-2 (it fails or does not run: no gauge, and the
  result is reported) are new. Branch map v2 is approved with all its §8 answers.
- **Exploratory analysis E5** (`exploratory-plan.md` §6b, as reconciled at `4cd2b77`) gets fixed
  sentences, T-E5-1 to T-E5-3.
- **Cross-references** follow the consolidated Methods: the anchor reading is in Methods §4.1.1.

**Re-verified 2026-12-03 against `main` `02175a0`, before any result.** After the pin `456537e`,
three commits on `main` (`e50650b`, `88fc3ff`, `f54b978`) and the D11 export (`b41b83c`,
`c219f93`; merged as `8e96935`) changed the analysis files named above. §0.6's stop condition
therefore applied: the verdict inventory in §1 had to be re-verified before any filling. The
reviser read no result: not `results/results.csv`, not `results/interim/`, not
`results/scorecard.md`, no export and no `diamond_fields.json` under `results/`. No analysis
command was run on real data. What was checked:

- **Every hunk** of `git diff 456537e 02175a0` over the six files, each classified in §0.9: 12
  hunks. Three change a docstring only. Five put a named constant where the same value stood. Four
  are export-only, the D11 export. **None could change a verdict, a string printed in
  `scorecard.md` or a byte of the three CSV exports.** `robustness.py`, `benefit.py` and
  `frozen.py` are byte-identical.
- **Every verdict state in §1 and §3–§9**, with its decision order, thresholds, tie helpers and
  printed labels, against the code at `02175a0`. **No verdict logic changed.** A mechanical check
  agrees. Drop the docstrings and replace the two domain-count constants by their value, 2: then
  `confirm.py`, `secondary.py` and the three unchanged files parse to the same syntax tree at
  `456537e` and at `02175a0`. In `scorecard.py`, 66 of its 69 top-level definitions are unchanged,
  among them `evaluate`, `render`, `exports` and the tree. The other three, and the four
  definitions D11 added, are the export's wiring (§0.9).
- **The ◆ fields against the export** `results/diamond_fields.json`. All 14 keys, the
  `deciding_controls` object and every `{{◆…}}` use were checked against `scorecard.diamond_fields`.
  §0.4, §0.6 and §1.2 now say how a filler reads the export; §0.9 lists the four edits this took.
- **Every `file:line` this template cites in a changed file.** Four lines were added near the top
  of `confirm.py` and of `secondary.py`, so 42 citations moved. In `scorecard.py`, D11 added lines
  only after line 1554, below every `456537e` line cited here. §0.9 maps each moved citation; the
  body keeps its `456537e` numbers. *Why not rewrite them:* 42 numbers rewritten by hand invite
  copy errors, and a map is checked once.

§0.6's diff check is re-pinned to `02175a0`, so that any later change to the six files trips the
stop condition again. §11's fill-record row that names the pin is re-pinned with it.

**Revised 2026-12-03 (task TV, phase C), still before any result.** The reviser read no result
and ran no script on data. The changes:

- **Exploratory analysis E2** (`exploratory-plan.md` §4; its script
  `docs/paper/exploratory/e2/e2.py`, approved at `39e5c92`, first written against `c75c778`) gets
  fixed sentences, T-E2-1 to T-E2-6 and T-E2-d1 to T-E2-d4.
- **§0.5** reads `_` in a template's state as a space, as §0.6 and §1.2 do, so that the code's
  `not_supported` matches the printed "not supported".

**Revised 2026-12-03 (task TV, phase D), still before any result.** The reviser read no result.

- **Exploratory analysis E1** gets a dated clarification (`exploratory-plan.md` §3,
  "Clarification, 2026-12-03, before any result"). On H5's replicates its one-sided bound is ≤ 0
  whatever the benefits, so T-E1-1 and T-E1-3 are marked unreachable, and T-E1-2 gets a mandatory
  clause with the run's count, `{{e1.structural_concordant_replicates}}`. The statistic and the
  reading rule are unchanged.

**Revised 2026-12-03 (task TV, phase E), still before any result.** The reviser read no result.
E5's script (`explore/e5`, approved at `d2583f0`) was merged into this branch first.

- **Exploratory analysis E5** follows the controller's rulings on E5's review (I1–I4, T1, T2,
  N1, N2, N5), with dated notes in `exploratory-plan.md` §6b:
  - a cell is affected iff a reading moves an Arm S primary checkpoint in it, and T-E5-1 and
    T-E5-2 are chosen by that flag;
  - T-E5-1 states the runs that only stop earlier, and T-E5-2 also counts the moved checkpoints;
  - the proxy is the validation top-1 at the checkpoint Arm S would have selected;
  - the kept-checkpoint clause is marked unreachable, and a sweep clause is new;
  - `{{e5.remeasured}}` is reading G;
  - every `{{e5.…}}` field names its key in `e5_summary.json`.

**Revised 2026-12-03 (task TV, fix round 1 of the template review), still before any result.**
The reviser read no result. `integrate/pre-push` (disclosures r4, E1 at `18fe632`, E2 at
`39e5c92`) was merged into this branch first. The changes:

- **One printing rule for the exploratory numbers** (§0.4): `scorecard.fmt`'s 4 decimals,
  `undefined` for null, counts as integers. A state is read from the script's code field, never
  from a printed number.
- **Exploratory analysis E1:** the template is chosen by `e1.template`; the script is cited at
  `18fe632`; the unreachable markers say "on this grid"; T-E1-2's mandatory clause has a stop.
- **Exploratory analysis E2:** pinned to `39e5c92`, and any other version is a stop (§0.6); a
  clause for `domain_sets_differ`; a clause, not a stop, for runs with no e\*; two wording fixes.
- **Exploratory analysis E5:** a second run when D26's re-measurement runs, and §11 records both;
  T-E5-2 states the bias's direction only where a final's checkpoint moves, and sweep-only cells
  get "not established" (template-review ruling I5); label and list fixes.
- **§10** recounts the unlabelled clauses by a stated rule; **§11** gains the scripts' commits
  and `inputs` maps.

---

## 0. How to fill this

### 0.1 The pipeline

```mermaid
flowchart LR
  accTitle: How the results template is filled
  accDescr: After P7 the final scorecard runs once and writes scorecard.md, three CSV exports and diamond_fields.json, which holds the ◆ fields. The figures tool reads the CSV exports and re-evaluates the verdicts. The filler copies values from scorecard.md and the exports into the fixed sentences below, picking each sentence by the verdict string. Any change of wording goes to the deviation log and the gate ledger.
  P7["P7 complete<br/>(gate ledger entry)"] --> SC["scorecard (once)<br/>results/scorecard.md<br/>grid.csv · benefit.csv · predictors.csv<br/>diamond_fields.json (the ◆ fields)"]
  SC --> FIG["tools/figures.py --root .<br/>F2–F8 (re-checks the exports)"]
  SC --> PICK["pick the sentence<br/>by the verdict string"]
  PICK --> FILL["copy the fields<br/>(4-dp strings as printed)"]
  FIG --> FILL
  FILL --> PAPER["paper §5"]
  FILL -. "any rewording" .-> LOG["§11 deviation log<br/>+ gate-ledger line"]
```

### 0.2 Which command produces which field

| Step | Command (repository root, after P7) | Produces | Fields it supplies |
|---|---|---|---|
| 1 | `CUDA_VISIBLE_DEVICES= uv run --frozen python -I -m jepa_mu.analysis.scorecard` | `results/scorecard.md`, `results/grid.csv`, `results/benefit.csv`, `results/predictors.csv`, `results/diamond_fields.json` (scorecard.py:1676-1687 at `02175a0`) | every `{{h1.…}}` to `{{frac_eq.…}}` field, printed in `scorecard.md` (§1 says where); every `{{benefit.csv: …}}` and `{{predictors.csv: …}}` field; every `{{◆…}}` field, from `diamond_fields.json` (§1.2) |
| 2 | `sha256sum results/scorecard.md results/{grid,benefit,predictors}.csv results/diamond_fields.json` | five digests | written into the §11 fill record before anything is copied |
| 3 | `CUDA_VISIBLE_DEVICES= uv run --frozen python -I tools/figures.py --in results --out <DIR> --root .` (branch `paper/figures`, once merged) | F2–F8: CSVs plus pgfplots snippets | the figures. It refuses unless the exports regenerate byte-identically, so the figures and the sentences come from one grid |
| 4 | only for a field marked ◆ whose printed value cannot settle it (§0.4); superseded for the ◆ fields by `results/diamond_fields.json` (§1.2) | the full-precision `Verdicts` object | see §0.4 |

The scorecard is run **once** on the final grid (05 §8.1: "evaluated once, after P7"). If it is
run again, the digests in step 2 must match. A different digest means the inputs changed. That
is an incident: stop and log it.

### 0.3 Field notation

| Notation | Meaning |
|---|---|
| `{{h1.rho_pooled}}` | the attribute path on `scorecard.Verdicts`, the object `scorecard.evaluate` returns (scorecard.py:287-298). Every such field is printed in `results/scorecard.md`. §1 gives the section |
| `{{h1.rho_dom[ts]}}` | a per-domain value. Domain keys are `ts`, `audio`, `tab`, in that order (`frozen.DOMAIN_ORDER`). In prose: `ts` → "time series", `audio` → "audio", `tab` → "tabular" |
| `{{h1.ci.lo}}`, `{{h1.ci.hi}}` | element 0 and element 1 of a `(lo, hi)` tuple |
| `{{benefit.csv: rule}}` | a value from the export, by the stated rule, for example a count of rows with `label = ok`. Booleans are spelled `True`/`False`, missing values are empty (`utils.log.format_cell`) |
| `{{◆name}}` | **not printed.** The code computes it internally, or it follows from printed values. Since D11 (2026-12-01) the scorecard also **exports** it, in `results/diamond_fields.json` under the key `name` (the same name without the ◆, for example `h1.n_high`); the fill is a lookup there. Its derivation rule is in §1.2, the spec of that export. Listed in the report's §3 |
| `{{◇name}}` | **not computed by any code, and outside the grid.** The template cannot be filled there until the gap is closed. Since `456537e` the only such fields are the held-out confirmation's (`{{◇ho.…}}`, T-HO-1 and T-HO-2): its amendment, filed before the two datasets' first GPU run, fixes its criterion and its code. (The exploratory analyses' fields, `{{e1.…}}`, `{{e2.…}}` and `{{e5.…}}`, come from their own scripts, which must exist before the fill; §8) |
| `*[if …]* —` | a conditional clause. It is appended, in the order listed, exactly when its trigger holds. Triggers read field values only. (Written `*[if …]* —`, not `[if …]:`, because a bracket followed by a colon at the start of a list item is a Markdown link-reference definition and disappears from the build.) |
| `{{Ck}}`, `{{◆deciding_controls}}` in a sentence | printed as "control C1" … "control C6", never a bare Cn: §7 uses C1–C7 for its threats (label hygiene, coordinator 2026-11-30). §7's items are written "threat C1", and the pre-declared exploratory analyses "exploratory analysis E1" … "E4" |
| \|U\|, f, T_b | the three statistics, named apart (r2 W2): \|U\| = `unstable_count` (H1, H4, H5, the global gate); f = `frac_unstable` (H2); T_b = μ's predictor-side scalar (H3b). "μ" alone names the theory's quantity, never a tested statistic |
| `{{list: X}}` | the items of X in their printed order, joined "A", "A and B", "A, B and C"; `none` if empty |

### 0.4 Numbers

- **Copy the scorecard's printed string.** `scorecard.fmt` prints 4 decimals, `undefined` for
  NaN, `—` for None, `yes`/`no` for booleans, `+inf`/`-inf` for infinities (scorecard.py:683-696).
  The sentence takes that string unchanged: no rounding to 2 decimals.
  *Why:* rounding a value that sits next to a threshold can make it look as though it met the
  threshold. For example, a ρ of 0.49996 is printed as 0.5000 but counts as below 0.5. Copying the
  printed string adds no new rounding, and the scorecard's tie rule (RD-B9) has already decided
  the comparison.
- **A ◆ field is read from `results/diamond_fields.json`** (§1.2 gives each key and the JSON
  shape): the key is the field's name without the ◆, and `{{◆deciding_controls}}` is the list
  `deciding_controls.controls`, not the whole object. The export decides every threshold at full
  precision through the verdict's own tie helper, so the filler counts nothing by hand. The hand
  derivation below is the rule the export implements, kept as a cross-check.
  **A ◆ derivation** (a count such as "in 2 of 3 domains") applies the threshold to the printed
  4-dp value. Only when the printed value *equals* the threshold to 4 dp (for example "0.5000"
  against 0.5) does the filler read the full-precision value. This read-only call re-runs the same
  frozen streams, so it returns the same numbers. It was written 2026-11-30 and has **not** been
  run:

  ```python
  # run from the repository root, CPU only: CUDA_VISIBLE_DEVICES= uv run --frozen python -I
  from pathlib import Path
  from jepa_mu.analysis import scorecard as sc, stats
  r = Path("results")
  inputs = sc.load_inputs(results_csv=r / "results.csv", cells_csv=r / "cells.csv",
                          runs_root=Path("runs"), configs=Path("configs"))
  v = sc.evaluate(inputs)
  print(repr(v.h1.rho_dom))  # then apply the threshold with stats.at_least / above / at_most / below
  ```

  A comparison is never re-implemented by hand: it always goes through the `stats` tie-aware
  helper that the verdict itself used (named in §1).
  Superseded for the ◆ fields by `results/diamond_fields.json` (§1.2). If a hand count ever differs
  from it, the export is authoritative and the difference means a hand error or files from
  different runs: check the step-2 digests.
- **Per-cell values** are copied from the scorecard's "Per-cell benefit" and "Signs and
  resolvability" tables (also 4 dp). They come from `benefit.csv` only when the scorecard does not
  print them.
- **The exploratory analyses' numbers** (`{{e1.…}}`, `{{e2.…}}`, `{{e5.…}}`, §8) are printed by
  one fixed rule, `scorecard.fmt`'s (scorecard.py:683-696 at `02175a0`): 4 decimals; `undefined`
  for an undefined value, which E2's and E5's JSON write as null (`scorecard.fmt` would print a
  null as "—"; here it is `undefined`); counts as integers, with a comma between thousands
  ("10,000"). E1 writes its non-integer numbers already printed by `scorecard.fmt`
  (`fmt = scorecard.fmt`, e1.py:130 at `18fe632`), so they are copied unchanged; its counts are
  raw integers, printed by the count rule above. E2 and E5 write full-precision floats
  (canonical JSON, 12 significant digits), and the filler prints them by this rule. A state, and so
  the template it selects, comes from the script's code field (`e1.template`;
  `e2.e2b.per_domain[d].reading_l2.code` and `e2.e2b.pooled.reading_c6.code`;
  `template_fields["T-E5-1 or T-E5-2"]`), never from a printed number. *Why:* a δ of 0.09996
  reads `within`, but prints as 0.1000; the code field has already settled the comparison at full
  precision (RD-B9).
- **LaTeX conversion is not rewording.** ρ → `$\rho$`, σ² → `$\sigma^2$`, figure and citation
  keys, and en-dashes are typography.

### 0.5 Selecting sentences

1. For each hypothesis, read its verdict string from the "Verdicts" table of `scorecard.md`.
2. Use **the one template whose state equals that string**, reading `_` in a state as a space
   (the code's `not_supported` is printed "not supported"). Templates are listed in the code's
   decision order, so the first match is the code's own answer.
3. Append every conditional clause whose trigger holds, in the listed order. A clause marked
   **mandatory** is always appended.
4. A verdict string that no template names, a stop condition (§0.6) or an UNRESOLVED marker on
   the path being filled means **stop**. Log it (§11) and do not improvise.

### 0.6 Stop conditions

- The scorecard refuses (exit ≠ 0): a partial run, no b1-anchor rows, a cells.csv copy that
  differs from the filed μ, and so on. No sentence is written. The refusal goes to the ledger.
- Any file cited in the header was changed after `02175a0`, the re-verified pin (§0.9; the
  original pin was `456537e`), checked with
  `git diff 02175a0 -- src/jepa_mu/analysis/{scorecard,confirm,secondary,robustness,benefit,frozen}.py`.
  A later merge that leaves these six files alone keeps the diff empty.
  The verdict inventory in §1 must then be re-verified against the new code before filling, and
  the re-verification logged.
- A guard in a template fails (for example `G-H1-1`).
- The fill reaches an UNRESOLVED marker that has no ledger ruling.
- The fill reaches T-HO-1 or T-HO-2 while the held-out confirmation's amendment does not exist.
- Under tree row 4, the controls that the row's printed label and its note name differ from
  `◆deciding_controls`, which is the list `deciding_controls.controls` in
  `results/diamond_fields.json` (§1.2; §9, T-TR-4).
- The export's `deciding_controls.h5` is not H5's verdict as `scorecard.md` prints it, read with
  `_` as a space (the code's `not_supported` is printed "not supported"). Then the export and the
  scorecard come from different runs.
- Exploratory analysis E2 was run from a version of `e2.py` other than `39e5c92`, the commit whose
  keys and states §8 was checked against on 2026-12-03 (§11 records the commit).
- Exploratory analysis E5 was run a second time, with `--fractions-remeasured` (§8), and that run's
  `readings.P` or `readings.E` differs from the first run's.
- `e1.structural_concordant_replicates` − `e1.discarded_replicates` < 1,001, so the inference in
  T-E1-2's mandatory clause does not follow (§8).

### 0.7 The no-rewording rule

**A sentence may only be filled, never reworded**, except for grammatical agreement. Agreement
means singular or plural ("cell is" / "cells are", "domain" / "domains"), a / an, list joining
(§0.3), and a capital at the start of a sentence. Nothing else counts as agreement. All of the
following are rewording:

- adding or removing a hedge or an intensifier ("strongly", "only", "nearly", "clearly");
- dropping a mandatory clause;
- merging or splitting sentences;
- reordering clauses;
- changing a verdict word;
- adding a sentence of interpretation to §5. Interpretation belongs in the Discussion, under the
  framing that the tree in §9 resolves (`branch-map-v2.md`; outline §4).

**Rewording is a deviation.** Each one is logged in §11 with the template ID, the old and new
text, the reason and the date, and it gets one gate-ledger line. The paper's Appendix A lists
every deviation from this template, in the same way as the pre-registration's deviations.

### 0.8 Register of discrepancies (the Xn markers)

Found while writing this template, by setting the code at `5b64eab` beside the binding texts.
Where the code has changed since, the "Code" column keeps what `5b64eab` did, marked "at
`5b64eab`", as the record of the discrepancy, and the "Effect" column says what `456537e` does. Four items were fixed in code on branch
`fix/analysis-prereg` (task X102; commits named per row): A1, A2, A3 and A4. B3's printed label
was aligned there too, and C4's docstring.
"pr" is `prereg/preregistration.md`; "ED" is `research/question/experiment-design.md`; "RQ" is
`research/question/research-question.md`; "outline" is `docs/paper/outline.md` at drafts HEAD
`21f7908`. The first draft took no side on any of them. Since wave 3, A3, B3 and C1–C4 carry the
ruling or the framing that settles them (marked **Ruled** or **Resolved**). Since `456537e`, A1
is resolved in code, so no item is UNRESOLVED. The controller's rulings behind A1–A4, B3 and C4
are provisional until the gate ledger records them, before P7. Branch map v2, which settles
C1–C3, was approved by the investigator on 2026-11-30 (`pre-result-rulings-2026-11-30.md`).

| Item | Code | Binding text | Effect on this template |
|---|---|---|---|
| **A1** budget-censored flag | at `5b64eab`: not computed by any analysis code; `grid.csv` has no `stopped_by` (benefit.py:792-807) | pr:2031-2032 (§10.7): "a cell where every S seed hits the cap is flagged as budget-censored"; 02-training.md:483-486: "flagged in the analysis export". Also unstated: does `hard_ceiling` count as "the cap", or only `compute_cap`? | **Resolved in code (`456537e`; controller ruling A1, provisional).** The scorecard computes two flags per cell from the Arm S runs' `stopped_by`, both in `benefit.csv`: `budget_censored_cap` (`compute_cap` only) is **the flag**, and `budget_censored_cap_or_ceiling` (`compute_cap` or `hard_ceiling`) is printed beside it as a **disclosure** (scorecard.py:167-172, 1247-1265). Each is three-valued (fix round 1, I1): yes only when all 5 planned Arm S seeds have a stop and each counts; no as soon as one seed stopped otherwise; undetermined ("—", empty in the export) while a seed has no rows. T-G-8 is now filled from the scorecard's "Arm S stops and budget censoring" section |
| **A2** realized unstable-mode count | at `5b64eab`: not computed or exported by the scorecard (`PREDICTOR_COLUMNS`, scorecard.py:160-171 at `5b64eab`) | pr:1835-1839 (§10.5): the per-cell count, and the secondaries κ = 2 and t = epoch 2, "are reported" | **Implemented (`456537e`).** The scorecard reports κ = 1 at t = epoch 5 (`realized_unstable_count`, the count), κ = 2 at t = epoch 5 and κ = 1 at t = epoch 2 (`_k2_t5`, `_k1_t2`), each the per-cell mean over the 3 Arm P seeds, in `predictors.csv` and in its "Realized unstable-mode count" section (scorecard.py:185-191, 1463-1503). A fourth combination, κ = 2 at t = 2, is computed but not pre-listed and not printed (N4). T-RC-1 is the sentence, written now, before P7 |
| **A3** H1 pass clause | at `5b64eab`: checks only the CI lower bound > 0 (confirm.py:299 at `5b64eab`) | pr:732-734 and RQ §4 (research-question.md:205-207) name "estimate > 0" and "CI excluding 0"; pr:756-758 equates them to "a lower bound > 0" | differs only if the percentile lower bound > 0 ≥ ρ_pooled. **Ruled (A3, controller, wave 3): H1 passes iff the pooled estimate > 0 and the CI lower bound > 0.** **The code follows it since `456537e`** (confirm.py:309; X102 commit `983e831`). T-H1-1 states both; guard G-H1-1 is now a consistency check |
| **A4** H2 exclusion reason | at `5b64eab`: the one-sided check runs before the edge rule (confirm.py:434-440 at `5b64eab`) | 04 §7.3 items 1-2 (04-evaluation.md:1050-1060): edge rule first; pr §5 H2 computed list numbers the edge rule 3 and the one-sided exclusion 4 (pr:972-983) | verdict-neutral (both exclude), and cannot fire under amendment 1 ("one-class domains: none"). **Aligned in code since `456537e`** (X102 commit `9a9f662`): the edge rule is checked first (confirm.py:444-453), and a one-sided domain is printed "untestable after G3", the prereg's words (pr:1234; scorecard.py:954-958) |
| **B1** H3 order | `falsified` is checked before `not_estimable` (secondary.py:494-498), as RD-B6 (amendment 1) reads it | pr:1049-1050 and 1063-1064 (§5 H3, Q5 gloss): "If all three components are ≤ 0, H3 is 'not estimable'", unconditionally | when every component is ≤ 0, two H3b mismatches with H1 passing give `falsified`, not `not_estimable`. **See D** (frozen reading) |
| **B2** H4 pass and a mechanism null | `pass` reads L1 and mediation only, not L2 (secondary.py:787-790), as RD-B7 reads it | pr:1075-1080 (§5 H4): "L1 holds and L2 fails" is a falsifier | H4 can pass while one domain is a mechanism-level null. T-H4-1's clause discloses it. **See D** (frozen reading) |
| **B3** tree row 4 | fires for any H5 ≠ pass: falsified or not supported, through any of C1-C6 (scorecard.py:558 at `5b64eab`); its label says "(1-epoch diagnostic ties μ)" (scorecard.py:203 at `5b64eab`) | 05:1325, pr:1111-1114 (§5 H5: "one-epoch-diagnostic parity kills the 'before any training' headline"), ED §9 (experiment-design.md:578: "μ beats the 1-epoch diagnostic?"), outline B2 (outline:177): all C6-specific | **Resolved (ruling B3, provisional; branch-map-v2 B2).** Row 4 fires for any H5 ≠ pass, and the text always names the deciding controls. "One-epoch parity" (the prereg reframe) is said only when H5 is falsified with control C6 among the falsifiers; otherwise the text says "value beyond [controls] not established". **Since `456537e` the printed label names the deciders too** (`row4_outcome`, scorecard.py:642-680; TREE_ROWS row 4 reads "H1+H2 pass, H5 does not pass", 239). It is still not copied into the paper: the paper's sentences name the same controls with their numbers |
| **C1** tree row 3 | H1, H2 and H5 pass; does not read L1 or L2 (scorecard.py:625) | outline B1 heading "(L1+L2 hold, H1+H2 pass, H5 passes)" (outline:166); ED §9 reaches the H1+H2 node only through L1 and L2 | **Resolved (branch-map-v2 B1).** Rows 3, 4 and 5 are the headline; rows 1 and 2 are per-domain chain clauses that sit beside it. Row 3 with row 1 or 2 is B1 "if the chain did not hold in every domain": no gauge, route not established |
| **C2** tree row 2 | fires when any one domain is a mechanism null (scorecard.py:624) | outline B4 "(L1 holds everywhere, L2 fails)" (outline:204) | **Resolved (branch-map-v2 B4).** B4 is a per-domain clause; the study-level sentence ("early collapse is not the bottleneck") is printed only if L1 holds in all three domains |
| **C3** "H1 holds, H5 fails" | row 4 needs H1 **and** H2 to pass (scorecard.py:626); with H2 failing, only row 5 (mixed) holds (627) | RQ §5 table (research-question.md:413): "H1 holds, H5 fails (1-epoch ties μ)" is the demotion branch | **Resolved (branch-map-v2 B6, §8 Q5, approved 2026-11-30).** "H1 holds, H5 fails" with H2 not passing is B6 "if H1 passed and H2 did not", which names H5's deciding controls; "one-epoch ties" only if control C6 falsified H5 |
| **C4** what anchor OK shows | the scorecard's docstring (scorecard.py:53-56 at `5b64eab`): the anchor rules out "the code's fault". At `456537e` the docstring takes the narrower reading (scorecard.py:53-59) | agree with the code: ED §9 (experiment-design.md:574), RQ §5 (research-question.md:414). Disagree: outline B3 (outline:193-200), Methods §4.1.1, `figures.md` F5/F8 | **Resolved (ruling C4, provisional; the docstring now agrees).** Anchor OK "makes an implementation fault less likely but does not rule it out"; never "proves the code sound". C-A-c carries the sentence |

### 0.9 Re-verification log (2026-12-03, before any result)

§0.6 asks for this log when the six analysis files change after the pin. They changed after
`456537e` in three commits on `main` (`e50650b`, `88fc3ff`, `f54b978`) and in the D11 export
(`b41b83c`, `c219f93`; merged as `8e96935`). They were re-verified against `main` `02175a0`. The
reviser read no result. At the fill, §11's row "re-verification of §1 against the code" cites
this log.

**Classes.** (a) docstring or comment only; (b) a named constant in place of a literal of the
same value; (c) export-only: it writes a new file and changes no verdict and no existing output
byte; (d) anything that could change a verdict, a printed string or an export byte. A (d) hunk
would have stopped the fill.

**The hunks** of `git diff 456537e 02175a0` over the six files (default context):

| # | File | Lines at `456537e` | Lines at `02175a0` | Commit | What changed | Class |
|---|---|---|---|---|---|---|
| 1 | `confirm.py` | 144 | 144–148 | `88fc3ff`, `f54b978` | `_MIN_DOMAINS = 2` becomes `MIN_DOMAINS = 2`, public so that the figure captions can read it, under a comment that lists its four pre-registered uses | (b) |
| 2 | `confirm.py` | 309, 312 | 313, 316 | `88fc3ff` | `_h1_verdict`'s two domain counts compare with `MIN_DOMAINS` | (b) |
| 3 | `confirm.py` | 413, 415 | 417, 419 | `88fc3ff` | `_h2_verdict`'s scored-domain minimum and falsifying count compare with `MIN_DOMAINS` | (b) |
| 4 | `scorecard.py` | 16 | 16 | `c219f93` | module docstring: only the ◆ export compares a statistic with a threshold | (a) |
| 5 | `scorecard.py` | 58 | 58 | `e50650b` | module docstring: "Methods §4.2.7" becomes "Methods §4.1.1", where the anchor reading now is (C4) | (a) |
| 6 | `scorecard.py` | 95–100 | 95–100 | `c219f93` | module docstring, "Exports": names `diamond_fields.json` | (a) |
| 7 | `scorecard.py` | 128 | 128 | `b41b83c`, `c219f93` | imports `H1_RHO_DOM`, `H2_BA`, `H2_FALSIFY_LB` from `frozen`, read only by `diamond_fields` | (c) |
| 8 | `scorecard.py` | 137 | 137 | `b41b83c` | imports `canonical_json`, used only to write the new file | (c) |
| 9 | `scorecard.py` | after 1554; 1563–1564 | 1555–1624; 1630 | `b41b83c`, `c219f93` | new `DIAMOND`, `_H1_FALSIFY_RHO` (0.0, the literal `_h1_verdict` uses) and `diamond_fields` (1564–1613); new `_taken`, which `_refuse_out` now calls; the refused set gains `diamond_fields.json` | (c) |
| 10 | `scorecard.py` | 1610–1622 | 1676–1693 | `b41b83c`, `c219f93` | `main` computes the ◆ bytes before any write (1679), writes `diamond_fields.json` after the three CSVs (1681–1682) and prints its path (1685); the `__main__` guard registers the running module under its import name (1692) | (c) |
| 11 | `secondary.py` | after 200 | 201–204 | `88fc3ff`, `f54b978` | new `H3_MIN_ORDER_DOMAINS = 2`, with a comment that names its two uses | (b) |
| 12 | `secondary.py` | 494, 499 | 498, 503 | `88fc3ff` | `_h3_verdict`'s `mismatches >= 2` and `matches >= 2` compare with `H3_MIN_ORDER_DOMAINS` | (b) |

**Counts:** 12 hunks: (a) 3, (b) 5, (c) 4, (d) 0. `robustness.py`, `benefit.py` and `frozen.py`
are byte-identical.

*Why hunks 1–3 count as (b):* the constant already existed, as `_MIN_DOMAINS = 2`. It was
renamed and kept its value, so every comparison reads the same 2, and no code reads the old name
any more (`figures.py` changed with it). Hunks 11 and 12 replace the literal `2` with a constant
whose value is 2.

*Why hunks 7–10 count as (c):*

- **Unchanged code.** In `scorecard.py`, 66 of the 69 top-level definitions are unchanged once
  docstrings are dropped. Among them are `evaluate`, `render`, `exports`, `tree_paths`,
  `row4_outcome`, `fmt` and every table writer. The three that changed are `_refuse_out`, `main`
  and the `__main__` guard. D11 added four: `DIAMOND`, `_H1_FALSIFY_RHO`, `diamond_fields` and
  `_taken`.
- **`diamond_fields` reads and never writes.** It reads the verdicts and the inputs. It runs after
  `render`. Its one lazy import, of `gate_blocks` for `SD_REVIEW_PTS`, loads seven modules whose
  top levels define constants only. `exports` formats through `repr` and `csv`, so no global state
  reaches its bytes.
- **The refusal is unchanged.** `--out` must end in `.md`, so adding `diamond_fields.json` to the
  refused set cannot refuse anything it did not refuse before. The refusal message is the same.
- **One new printed line, outside `scorecard.md` and the exports.** The command's own output
  lists one more written path. No step of §0.2 reads that output.
- **One new way to fail, and it is a stop.** If `diamond_fields` raised, the run would stop before
  writing anything, and §0.6 treats that as a refusal. Its helpers return False on NaN, and the
  inputs it indexes have every domain, so it was not found to raise.
- **D11's own test agrees.** It checks that `scorecard.md` and the three CSVs are the bytes the
  code computes without the new file
  (`test_diamond_final_run_writes_canonical_json_and_changes_no_export`).

*Why none of hunks 1–6, 11 and 12 can reach an output:* the scorecard prints no docstring and no
digest of its own source, and every changed comparison reads the same integer. This was also
checked mechanically. Drop the docstrings and replace `_MIN_DOMAINS`, `MIN_DOMAINS` and
`H3_MIN_ORDER_DOMAINS` by 2: `confirm.py`, `secondary.py`, `robustness.py`, `benefit.py` and
`frozen.py` then parse to the same syntax tree at `456537e` and at `02175a0` (Python `ast`). A
control copy with `MIN_DOMAINS = 3` was caught.

**The ◆ fields against the export.** `scorecard.diamond_fields` (scorecard.py:1564-1613 at
`02175a0`) computes all 14 fields of §1.2 under §1.2's names. Each rule applies the threshold and
the tie helper that the verdict itself uses: `stats.at_least`, `stats.at_most`, the strict `>` of
`SD_REVIEW_PTS`, and `robustness.deciding_controls`. For `h2.below_domains` the export uses
`stats.below`, the exact complement of the pass's `stats.at_least`. Every `{{◆…}}` in this template
names one of the 14 keys. Four template edits were needed so that the text reads the export as it
is:

1. §0.4 now leads with the lookup.
2. §0.6 names `deciding_controls.controls`, and stops on an `h5` mismatch.
3. §1.2 says that `deciding_controls.h5` is the code's name for the verdict (`not_supported`,
   printed "not supported"), what `|count` means, and that the file holds no float.
4. §1.2's `◆h1.n_high` rule no longer says "printed", because the export applies it at full
   precision.

**Moved-line map** (`456537e` → `02175a0`). The body's citations are those of `456537e`; this
rule translates them:

- `confirm.py`: lines 1–143 unchanged; 144 → 144–148; every line from 145 on, +4.
- `secondary.py`: lines 1–200 unchanged; four lines inserted after 200; every line from 201 on,
  +4.
- `scorecard.py`: lines 1–1554 unchanged (16, 58, 95–100, 128 and 137 changed in place, none of
  them cited). After 1554, D11 inserted code:

  | Lines at `456537e` | Shift |
  |---|---|
  | 1555–1557 | +61 |
  | 1558–1562 | +67 |
  | 1563–1564 | become 1630 |
  | 1565–1612 | +66 |
  | 1613 | +67 |
  | 1614–1621 | +69 |
  | 1622 | +71 |

  Only §0.2 cites a line after 1554. It cites the code D11 added, at `02175a0`'s numbers.
- `robustness.py`, `benefit.py`, `frozen.py`: unchanged.

Every citation of a moved line:

| Where | At `456537e` | At `02175a0` |
|---|---|---|
| §0.8 A3 | confirm.py:309 | 313 |
| §0.8 A4 | confirm.py:444-453 | 448-457 |
| §0.8 B1 | secondary.py:494-498 | 498-502 |
| §0.8 B2 | secondary.py:787-790 | 791-794 |
| §1.1 H1 | confirm.py:151-165 | 155-169 |
| §1.1 `h1_leverage` | confirm.py:364-381 | 368-385 |
| §1.1 H2 | confirm.py:168-185 | 172-189 |
| §1.1 H3 | secondary.py:210-238 | 214-242 |
| §1.1 H4 | secondary.py:241-262 | 245-266 |
| §1.1 anchor | secondary.py:265-271, 830-860 | 269-275, 834-864 |
| §1.2 `◆h1.n_high` | confirm.py:308 | 312 |
| §1.2 `◆h1.n_low` | confirm.py:311 | 315 |
| §1.2 `◆h2.n_scored` | confirm.py:464 | 468 |
| §1.2 `◆h2.res[d]` | confirm.py:443 | 447 |
| §1.2 `◆h2.fals_domains` | confirm.py:415 | 419 |
| §1.2 `◆h2.below_domains` | confirm.py:417 | 421 |
| §1.2 `◆h3.n_match`, `◆h3.n_mismatch` | secondary.py:491-492 | 495-496 |
| §3 `_h1_verdict` | confirm.py:292-314 | 296-318 |
| §3 steps 1–4 | 305-306; 308-310; 311-313; 314 | 309-310; 312-314; 315-317; 318 |
| §4 `_h2_verdict` | confirm.py:408-419 | 412-423 |
| §4 steps 1–4 | 413-414; 415-416; 417-418; 419 | 417-418; 419-420; 421-422; 423 |
| §4 domain status | confirm.py:437-464 | 441-468 |
| §4 edge rule | confirm.py:447-450 | 451-454 |
| §4 one-sided exclusion | confirm.py:451-453 | 455-457 |
| §5 `_link` | secondary.py:707-721 | 711-725 |
| §5 `_mediation` | secondary.py:724-734 | 728-738 |
| §5 localizing calls | secondary.py:769-776 | 773-780 |
| §5 the verdict | secondary.py:787-796 | 791-800 |
| §5 C-H4-a | secondary.py:777-778 | 781-782 |
| §5.1 anchor states | secondary.py:830-860 | 834-864 |
| §6 `_h3_verdict` | secondary.py:482-501 | 486-505 |
| §6 steps 1–4 | 494-495; 496-498; 499-500; 501 | 498-499; 500-502; 503-504; 505 |

That is 42 citations: 41 ranges, with secondary.py:830-860 cited twice. A script checked that each
range starts and ends on the same code at both commits; only the (b) lines differ, by the
constant's name. Citations that did not move:

- confirm.py:141 and 142;
- secondary.py:48-57, 190 and 191;
- every `scorecard.py` citation up to line 1554.

Citations marked "at `5b64eab`" are a historical record and are not mapped.

**Four citations were already one line off at `456537e`.** The code they describe is as the text
says; only the numbers are off. They are corrected here rather than in the body:

| Where | Cited | The line meant |
|---|---|---|
| §0.3, `scorecard.Verdicts` | scorecard.py:287-298 | 288-299 |
| §0.8 C1, tree row 3 | scorecard.py:625 | 626 |
| §0.8 C2, tree row 2 | scorecard.py:624 | 625 |
| §0.8 C3, tree rows 4 and 5 | scorecard.py:626; 627 | 627; 628 |

---

## 1. Field dictionary and the verdict inventory

### 1.1 Where each field is printed

| Field family | Source (dataclass, file:line) | Printed in `scorecard.md` |
|---|---|---|
| `h1.verdict`, `h1.rho_pooled`, `h1.ci`, `h1.rho_dom[d]`, `h1.undefined`, `h1.dropped_replicates`, `h1.incomplete`, `h1.band`, `h1.mc_fragile` | `confirm.H1Result` (confirm.py:151-165) | "## H1 — within-domain rank transport (confirmatory)" (scorecard.py:924-942); verdict also in "## Verdicts" |
| `h1_leverage[d]` (min, max) | `confirm.h1_leverage` (confirm.py:364-381) | H1 table, column "Leave-one-dataset-out range (report only)" |
| `h2.verdict`, `h2.n_resolvable`, `h2.scored`, `h2.excluded[d]`, `h2.ba[d]`, `h2.ci[d]`, `h2.band[d]`, `h2.mc_fragile[d]` | `confirm.H2Result` (confirm.py:168-185) | "## H2 — balanced sign prediction (confirmatory)" (scorecard.py:943-978), the table's "Status" column |
| `h3.*`: `verdict`, `share`, `share_ci`, `components[k]`, `raw[k]`, `shares[k]`, `shares_ci[k]`, `zeroed`, `v_bar`, `n_b`, `n_d`, `coef_b`, `coef_d`, `order_match[d]`, `order_undefined`, `alpha[d][b]`, `order_match_rate[d]`, `incomplete`, `degenerate`, `discarded_replicates`, `undefined_share_replicates`, `interaction_dominated` | `secondary.H3Result` (secondary.py:210-238); `k` ∈ `sigma2_b`, `sigma2_d`, `sigma2_bc` | "## H3 — variance decomposition (secondary)" (scorecard.py:979-1025); `interaction_dominated` only through the tree (row 6) and its note (scorecard.py:911-914) |
| `h4.*`: `verdict`, per domain `l1`, `l1_rho`, `l1_ci`, `l2`, `l2_rho`, `l2_ci`, `rho_mu_d`, `mediation`, `mediation_gap`, `mediation_gap_ci`, `sign_agree`, `localizing`; `mu_beats_trajectory`, `mc_fragile[l1/l2][d]`, `undefined_replicates`, `incomplete` | `secondary.H4Result` (secondary.py:241-262) | "## H4 — early-rank links (secondary, localizing)" (scorecard.py:1026-1080) |
| `anchor` (None or `AnchorResult`: `ci[cell]`, `ok`, `mc_fragile[cell]`), `anchor_notes` | scorecard.py:566-591; secondary.py:265-271, 830-860 | "### Anchor OK" (scorecard.py:1081-1094); "anchor OK" row of "## Verdicts" |
| `h5.*`: `verdict`, per control `delta_rho`, `bound`, `band`, `mc_fragile`, `dropped`, `discarded_replicates` | `robustness.H5Result` (robustness.py:159-169); controls `C1`…`C6` | "## H5 — μ against the trivial controls (secondary)" (scorecard.py:1095-1118) |
| `deciding_controls` | `robustness.deciding_controls` (robustness.py:457-465) | **only** under tree row 4: in the row's printed label (`row4_outcome`, scorecard.py:642-680) and in the note under the table, with each control's Δρ̂ and bound (scorecard.py:893-903). Otherwise ◆: the controls with `bound` ≤ 0 if H5 is falsified, else those not cleared (rule below) |
| `global_gate.*`: `rho_global`, `passed`, `r_hat`, `rho_dis`, `flagged`, `discarded_splits` | `robustness.GlobalGate` (robustness.py:172-181) | "## Global gate (secondary, demoted) and frac_unstable_eq (exploratory)" (scorecard.py:1119-1127) |
| `frac_eq.*`: `rho[d]`, `pooled`, `ci[k]`, `discarded[k]` | `robustness.FracEq` (robustness.py:184-191) | the same section, its table (scorecard.py:1128-1137) |
| `tree_paths` | `scorecard.tree_paths` (scorecard.py:617-631) | "## Tree path" (scorecard.py:868-917), with its notes; row 4's label from `row4_outcome` (642-680) |
| per-cell: `label`, `resolvable`, `flagged_k`, `flagged`, `delta`, `d`, `d_ci_lo/hi`, `delta_hybrid_lo/hi`, `s_p`, `s_s`, `s_pooled`, `delta_fix`, `delta_fix_status`, `arm_r_floor`, `arm_r_n`, `knn{10,20,200}_d`, `attentive_delta` | `benefit.BENEFIT_COLUMNS` + `scorecard.BENEFIT_CSV_COLUMNS` (benefit.py:755-790; scorecard.py:173-178) | `benefit.csv`; partly in "## Per-cell benefit" and "## Signs and resolvability" (scorecard.py:1142-1234) |
| per-cell, Arm S stops: `budget_censored_cap` (the flag), `budget_censored_cap_or_ceiling` (disclosure); each yes, no or undetermined | `scorecard.BUDGET_CENSORED` and `budget_censored` (scorecard.py:167-172, 1247-1265); `benefit.csv` (True, False or empty) | "## Arm S stops and budget censoring (disclosure; enters no verdict)" (scorecard.py:1281-1328): a per-cell table with the tally of Arm S stops (for example "compute_cap 3, no rows 2"), then the lines "Flagged: …" and "Undetermined (an Arm S seed has no rows): …", each listing the cells per column |
| per-cell, realized counts: `realized_unstable_count` (κ = 1, t = epoch 5, primary), `realized_unstable_count_k2_t5`, `realized_unstable_count_k1_t2`; each the mean over the 3 Arm P seeds, or None | `scorecard.REALIZED` and `realized_means` (scorecard.py:185-191, 1463-1474); `predictors.csv` (scorecard.py:192-204) | "## Realized unstable-mode count (pre-listed secondary; reported, never promoted)" (scorecard.py:1477-1503), one column per count, headed "κ = 1, t = epoch 5 (primary)", "κ = 2, t = epoch 5", "κ = 1, t = epoch 2"; `—` where a seed's count is undefined |
| the as-implemented rules (#29, #33, #56, N4) | `scorecard.AS_IMPLEMENTED` (scorecard.py:717-743) | the header's bullet "As-implemented rules (disclosure only; no verdict changes)" (scorecard.py:771-775) |
| `kNN ρ[d, k]`, attentive Δ per domain with `n_params` | `benefit.knn_rho`, `benefit.attentive_delta` | "## Context (never an input to H1–H5)" (scorecard.py:1331-1378); not exported |

### 1.2 The ◆ derivations (computed internally, or derived from printed values)

Since D11 (2026-12-01) every field below is exported by the scorecard's final run in
`results/diamond_fields.json` (canonical JSON, a fourth derived file beside the three CSVs; an
`--interim` run does not write it), under the key shown here without the ◆: `h1.n_high`,
`h1.n_low`, `h1.low_domains`, `h2.n_scored`, `h2.res` and `h2.as_filed` (objects keyed by `ts`,
`audio`, `tab`), `h2.fals_domains`, `h2.below_domains`, `h3.n_match`, `h3.n_mismatch`,
`h4.not_holding`, `h4.med_failing`, `deciding_controls` and `n_sd_above`. Domain lists are in
domain order. The export applies each rule below to the full-precision values with the verdict's
own tie helpers, so the §0.4 re-read for a value that sits on a threshold is no longer needed for
these fields. `deciding_controls` is an object, `{"h5": <H5's verdict>, "controls": [...]}`, so
that the list says which of the two rules below produced it; `controls` is empty when H5 passes.
Every `{{◆deciding_controls}}` placeholder, every `∈ ◆deciding_controls` trigger and the §0.6 and
T-TR-4 comparison read `deciding_controls.controls`. `deciding_controls.h5` is H5's verdict as the
code names it. It must equal the printed H5 verdict once `_` is read as a space (`scorecard._word`
prints `not_supported` as "not supported"); if it does not, §0.6 stops the fill (a cross-check).
The keys are flat top-level names that contain a dot (read
`obj["h1.n_high"]`, not a nested `obj["h1"]["n_high"]`), and `h2.res[d]` and `h2.as_filed[d]` read
`obj["h2.res"][d]` and `obj["h2.as_filed"][d]`. `{{◆h2.fals_domains|count}}` is the length of the
list `h2.fals_domains`. The export holds no float, only counts, booleans, domain and control names
and H5's verdict, so canonical JSON's 12-digit rounding of floats never touches it.

| Field | Rule (with the tie helper the verdict uses) | Code that computes it internally |
|---|---|---|
| `◆h1.n_high` | number of domains with `h1.rho_dom[d]` ≥ 0.5 (`stats.at_least`; `undefined` does not count) | confirm.py:308 |
| `◆h1.n_low` | number of domains with `h1.rho_dom[d]` ≤ 0 (`stats.at_most`; `undefined` does not count) | confirm.py:311 |
| `◆h1.low_domains` | those domains, in domain order | — |
| `◆h2.n_scored` | number of entries in `h2.scored` | confirm.py:464 |
| `◆h2.res[d]` | resolvable cells in domain d: the scorecard's line "Resolvable: ts k of n; …" (scorecard.py:1157-1175) | confirm.py:443 |
| `◆h2.fals_domains` | the scored domains whose `h2.ci[d].lo` ≤ 0.5 (`stats.at_most`) | confirm.py:415 |
| `◆h2.below_domains` | the scored domains whose `h2.ba[d]` < 0.75 (`stats.below`, the exact complement of the pass's `stats.at_least`) | confirm.py:417 |
| `◆h2.as_filed[d]` | True iff d is scored and, in the scorecard's "Signs and resolvability" table, every row of d with Resolvable = yes has the same "Filed class" (+ or −). Then `h2.ba[d]` = 0.5000 and `h2.ci[d]` = [0.5000, 0.5000] (prereg §5 H2, computed-list item 4: "scored as filed") | not flagged anywhere |
| `◆h3.n_match`, `◆h3.n_mismatch` | domains with H3b "match", and with "mismatch", from the H3b table (`undefined` counts as neither) | secondary.py:491-492 |
| `◆h4.not_holding` | domains whose `h4.l1[d]` is `indeterminate` or `undefined` | — |
| `◆h4.med_failing` | domains whose `h4.mediation[d]` is `fails` or `undefined` | — |
| `◆deciding_controls` | if H5 is falsified: the controls with `bound` ≤ 0. If H5 is not supported: the controls without (`delta_rho` ≥ 0.10 and `bound` > 0) | robustness.py:457-465 |
| `◆n_sd_above` | cells with `benefit.csv` `s_p` > 4.0 or `s_s` > 4.0 (`gate_blocks.SD_REVIEW_PTS`, strict >) | gate_blocks.py:552-557 (per phase only) |

---

## 2. §5.1 The benefit grid — Figures F2 and F2b

These sentences describe the artifact. They carry no verdict, and every branch uses them. The
cell states come from `benefit.py`: `label` ∈ {`ok`, `incomplete`, `unresolvable`}
(benefit.py:112, assigned at 495 and 522). Resolvability is the hybrid interval's strict
exclusion of 0 (benefit.py:368-397). The audit flag is `flagged_k` (benefit.py:325-339, RD-A3).

**T-G-1 · the grid (mandatory).**
> The grid has 24 cells: 3 backbones × 8 datasets, 9 time-series, 6 audio and 9 tabular (gate 3
> dropped no slot; amendment 1). Of these, {{benefit.csv: rows with label = ok}} have a complete
> seed set and a defined hybrid interval, {{benefit.csv: rows with label = incomplete}} are
> incomplete, and {{benefit.csv: rows with label = unresolvable}} are complete but have an
> undefined hybrid interval (Figure F2).

**T-G-2 · resolvability (mandatory).**
> {{benefit.csv: rows with resolvable = True}} of the 24 cells are sign-resolvable: their hybrid
> 95% interval for Δ, Δ̂ ± t₀.₉₇₅,df · SE, excludes 0 strictly ({{◆h2.res[ts]}} of 9 time-series,
> {{◆h2.res[audio]}} of 6 audio, {{◆h2.res[tab]}} of 9 tabular cells; Figure F2, heavy outline).

**T-G-3 · incomplete cells.** [if any `label = incomplete`]
> {{list: cell_id where label = incomplete}} could not be completed: a run failed and was not
> recovered. Each is reported with its partial Δ and d (Appendix B), is dropped from every rank
> statistic (H1, H3, H4, H5 and the global gate) before any resampling, and stays in H2's
> denominator as not resolvable (RD-B4; prereg §10.4).

**T-G-4 · unresolvable cells.** [if any `label = unresolvable`]
> In {{list: cell_id where label = unresolvable}}, the hybrid interval is undefined (a zero
> standard error or an undefined Welch df), so the cell is not sign-resolvable (prereg §10.4).

**T-G-5 · a zero pooled SD (the G10 case).** [if `h3.degenerate` ≠ none]
> In {{h3.degenerate}}, every run of both arms has the same accuracy, so the pooled seed SD is
> exactly 0 and d is ±∞, or 0 when Δ = 0, by the pre-registered convention. Such a cell keeps its
> rank in H1, H4, H5 and the global gate, because ranks handle ±∞. It is left out of H3's mean
> squares and of v̄, because an infinite d has no variance decomposition (secondary.py:48-57). F2
> labels its interval "CI unbounded".

- **Disclosure:** leaving such a cell out of H3 is one of the as-implemented rules (#33, T-AI-1).
  It rests on the controller ruling of Task 14, not on a frozen reading.

**T-G-6 · audit flags (RD-A3).** Two states.
- *(a)* [if any `flagged = True`]
  > The retrieval audit (MRR against a 1,000-permutation null, per Arm P primary) flagged
  > {{benefit.csv: rows with flagged = True}} cell(s) as degenerate:
  > {{list: "cell_id (flagged_k/3)"}}. A flagged cell stays in every statistic, because a
  > collapsed representation is what low μ predicts (prereg §10.3). It is marked † in F2 and with
  > a triangle in F3–F5.
- *(b)* [otherwise]
  > The retrieval audit flagged no Arm P primary as degenerate (prereg §10.3).

**T-G-7 · the variance trigger (05 §5.5 item 3).** Two states.
- *(a)* [if `◆n_sd_above` > 0]
  > {{◆n_sd_above}} cell(s) have an arm seed SD above the 4-point review trigger
  > ({{list: "cell_id (arm, SD)"}}). The trigger opens a review that may only look for a bug or
  > record a fact. It changed no threshold, seed or arm (05 §4.4; gate ledger
  > {{ledger entries}}).
- *(b)* [otherwise]
  > No cell has an arm seed SD above the 4-point review trigger.
- **Mandatory caveat:** power was planned at seed SDs of about 1–2 pts (threat S2).

**T-G-8 · budget-censored cells (prereg §10.7; mandatory).** The pre-registration promises this
flag ("a cell where every S seed hits the cap is flagged as budget-censored", pr:2031-2032). Since
`456537e` the scorecard computes it (A1, §0.8) in its section "Arm S stops and budget censoring
(disclosure; enters no verdict)". The state is read from the column `budget_censored_cap`, the
flag. The pre-registration names the compute cap; whether Arm S's runaway guard, `hard_ceiling`
(three times the Arm P epoch cap), also counts as "the cap" it does not say. So the wider reading,
`budget_censored_cap_or_ceiling`, is disclosed beside the flag and never replaces it (controller
ruling A1, provisional). Three states, from the scorecard's "Flagged:" and "Undetermined …:"
lines.

- *(a)* [some cell has `budget_censored_cap` = yes]
  > {{benefit.csv: rows with budget_censored_cap = True}} cell(s) are budget-censored: all five
  > Arm S seeds stopped at the compute cap before plateauing ({{list: cell_id where
  > budget_censored_cap = True}}), so Δ there is benefit over a compute-limited baseline
  > (prereg §10.7; threat C3).
- *(b)* [no cell is flagged, and some cell's flag is undetermined]
  > No cell is flagged as budget-censored. In {{list: cell_id where budget_censored_cap is
  > empty}}, an Arm S seed has no rows; every Arm S stop that exists there was at the compute
  > cap, so whether the cell is censored is undetermined, and it is not counted either way.
- *(c)* [no cell is flagged or undetermined]
  > No cell is budget-censored: in every cell, at least one Arm S seed stopped other than at the
  > compute cap (prereg §10.7).
- **Mandatory disclosure, with every state:** "Counting Arm S's runaway guard (`hard_ceiling`) as
  the cap as well would flag {{list: cell_id where budget_censored_cap_or_ceiling = True}}. The
  flag above counts the compute cap only, the stop the pre-registration names. Neither enters a
  verdict or a statistic."
  - *[if some cell's `budget_censored_cap_or_ceiling` is empty]* — append "Under that reading,
    {{list: cell_id where budget_censored_cap_or_ceiling is empty}} {{is|are}} undetermined."
- *Why three states:* the pre-registration asks whether *every* Arm S seed hit the cap. One seed
  that stopped otherwise settles "no", whatever the others did. "Yes" needs all five seeds'
  stops. A seed with no rows (a failed run that was not recovered) leaves the question open, and
  the code prints it as undetermined rather than guessing (fix round 1, I1).

**T-G-9 · the fixed-horizon re-read (mandatory).**
> Δ_fix, Arm P seed 0's linear test accuracy at the fixed horizon H_fix minus the mean of the
> five Arm S primaries, is a point estimate with no CI (RD-C2). It is available for {{benefit.csv: rows with delta_fix_status = ok}} cells
> [if any other status: and missing for {{list: "cell_id (delta_fix_status)"}}]. It is reported
> per cell in Appendix C and enters no hypothesis.

**T-G-10 · the Arm R floor (mandatory).**
> Each cell's Arm R floor, the linear-probe accuracy of a frozen random-initialisation encoder
> averaged over its {{benefit.csv: arm_r_n}} Arm R runs (up to 3), is shown in Figure F2b. It is
> context and enters no hypothesis.

---

## 3. §5.2 H1 — within-domain rank transport (confirmatory) — Figure F3

**Decision order in code** (`confirm._h1_verdict`, confirm.py:292-314). Each comparison goes
through the RD-B9 tie helpers.

1. `rho_pooled` is undefined → `not_supported` (305-306);
2. `n_high` ≥ 2 **and** `rho_pooled` > 0 **and** `ci.lo` > 0 → `pass` (308-310);
3. `ci.lo` ≤ 0 **or** `n_low` ≥ 2 → `falsified` (311-313);
4. otherwise → `not_supported` (314).

The states are `H1Verdict = Literal["pass", "falsified", "not_supported"]` (confirm.py:141).
Step 2 follows ruling A3 since `456537e`: the pass clause names two conditions on the pooled
estimate, "> 0" and "CI excluding 0", and the code now checks both. *Why both:* a percentile
interval need not contain its own point estimate. When the bootstrap distribution is skewed, the
lower bound can sit above 0 while the estimate itself is at or below 0, and a pooled correlation
that is not positive is not a positive result. The falsifier still reads the lower bound only, as
the pre-registration does.

**T-H1-0 · not_supported, with no defined domain** (step 1).
> H1 is not supported: the within-domain Spearman ρ(|U|, d) is undefined in every domain, so the
> pooled estimate is undefined and neither the pass clause nor the falsification clause can be
> met (prereg §5 H1; Figure F3). This is reported as no support, never as a partial pass.

**T-H1-1 · pass** (step 2).
> H1 passes. Within domains, the filed unstable-mode count |U|, which at our initialisation orders
> cells as their mode dimension does, ranks the benefit effect size d with Spearman ρ =
> {{h1.rho_dom[ts]}} (time series), {{h1.rho_dom[audio]}} (audio) and {{h1.rho_dom[tab]}}
> (tabular), reaching the pre-registered +0.5 in {{◆h1.n_high}} of 3 domains. The pooled
> hierarchical estimate, ρ_pooled = {{h1.rho_pooled}}, is above 0, and its 95% nested
> cluster-bootstrap CI, [{{h1.ci.lo}}, {{h1.ci.hi}}], has its lower bound above 0 (Figure F3).

- **Guard G-H1-1 (consistency):** if `h1.rho_pooled` ≤ 0 while the verdict is `pass`, **stop**.
  Since `456537e` the code checks both conditions of ruling A3 (step 2), so this cannot happen
  unless the code that ran is not the code this template was written against (§0.6).
- **C-H1-h is mandatory with this template**, and it follows the pass sentence directly: a pass
  is a statement about a count whose within-domain order is that of the mode dimension.

**T-H1-2 · falsified** (step 3). Pick the clause by which condition holds. Use both, joined by
"and", if both hold.
> H1 is falsified: {{clause}}. Within domains, ρ(|U|, d) = {{h1.rho_dom[ts]}} (time series),
> {{h1.rho_dom[audio]}} (audio) and {{h1.rho_dom[tab]}} (tabular), and the pooled estimate is
> ρ_pooled = {{h1.rho_pooled}} (Figure F3).

- clause (a) [`h1.ci.lo` ≤ 0]: "the pooled estimate's 95% CI, [{{h1.ci.lo}}, {{h1.ci.hi}}], has
  its lower bound at or below 0"
- clause (b) [`◆h1.n_low` ≥ 2]: "ρ(|U|, d) is at or below 0 in {{◆h1.n_low}} of 3 domains
  ({{◆h1.low_domains}})"
- *[if `h1.ci.hi` < 0]* append — "The whole interval lies below 0: |U| orders the cells in the reverse
  direction, which the pre-registration counts as falsification (prereg §5 H1, closure Q2)."

**T-H1-3 · not_supported, neither clause met** (step 4).
> H1 is not supported: neither the pass clause (ρ ≥ +0.5 in at least 2 of 3 domains, a pooled
> estimate above 0 and a pooled CI lower bound above 0) nor a falsification clause is met.
> Within domains, ρ(|U|, d) = {{h1.rho_dom[ts]}} (time series), {{h1.rho_dom[audio]}} (audio)
> and {{h1.rho_dom[tab]}} (tabular), with {{◆h1.n_high}} domain(s) at or above +0.5 and
> {{◆h1.n_low}} at or below 0. The pooled estimate is ρ_pooled = {{h1.rho_pooled}}, 95% CI
> [{{h1.ci.lo}}, {{h1.ci.hi}}]. This is
> reported as no support, never as a partial pass (prereg §5 H1; Figure F3).

- *[if `◆h1.n_high` ≥ 2, `h1.ci.lo` > 0 and `h1.rho_pooled` ≤ 0]* — append "The pooled CI's lower
  bound is above 0, but the pooled estimate itself is not, so the pass clause's first condition
  fails (ruling A3, a skewed bootstrap distribution)." This is the one case that ruling A3
  changed, and it can only end here: with the lower bound above 0, the falsification clause needs
  ρ ≤ 0 in two domains, which at least two domains at or above +0.5 rule out.

**Conditional clauses for every H1 state**, in this order:

- **C-H1-a** [`h1.undefined` ≠ none, and the verdict is not T-H1-0]: "ρ(|U|, d) is undefined in
  {{h1.undefined}}, where d is constant over the domain's cells. That domain meets neither clause,
  and the pooled estimate and its CI are formed over the remaining domains with the weights
  renormalized (prereg §5 H1)."
- **C-H1-b** [`h1.incomplete` ≠ none]: "{{h1.incomplete}} {{is|are}} incomplete and dropped from
  the ranks before any resampling (RD-B4)."
- **C-H1-c** [`h1.dropped_replicates` > 0]: "{{h1.dropped_replicates}} of 10,000 bootstrap
  replicates had no defined domain and were discarded."
- **C-H1-d** [`h1.mc_fragile` = yes]: "The lower bound is Monte-Carlo-fragile: its
  order-statistic band, [{{h1.band.lo}}, {{h1.band.hi}}], straddles 0, so another random stream
  could have put it on the other side. The verdict stands as computed (RD-B2)."
- **C-H1-e** (mandatory): "Leave-one-dataset-out ranges of ρ (report only): time series
  [{{h1_leverage[ts].min}}, {{h1_leverage[ts].max}}], audio [{{h1_leverage[audio].min}},
  {{h1_leverage[audio].max}}], tabular [{{h1_leverage[tab].min}}, {{h1_leverage[tab].max}}].
  Audio has two datasets, so its range takes values in {−1, −½, ½, 1} and is not interpreted
  (prereg §10.6)."
- **C-H1-f** (mandatory; the per-domain whiskers in F3): "F3's per-domain whiskers are these
  leave-one-dataset-out ranges, not CIs. H1 files a CI for the pooled estimate only."
- **C-H1-g** (mandatory, for T-H1-2 and both not_supported templates): "At the planned seed
  noise, H1's power is 0.44 at a true within-domain ρ of about 0.6 (prereg §10.6), so a non-pass
  at moderate true correlations is weak evidence of absence."
- **C-H1-h** (mandatory, every state; with T-H1-1 it follows the pass sentence directly): "|U| is
  the initialisation-time count. It is saturated (unstable fraction ≥ 0.99) in 10 of the 24
  primary cells. Within every domain it orders no pair of cells oppositely to the mode dimension
  n_data · n_pred, and differs from it only by breaking that dimension's ties, a fact established
  from the filed predictions before any result (`exploratory-plan.md` §3). This grid therefore
  cannot show |U| carrying ranking information beyond that dimension. H5 (§5.6) tests the data-side
  and predictor-side counts one at a time, and exploratory analysis E1 compares |U| with their
  product."
- **C-H1-i** (mandatory, every state): "The filed standard deviation of |U| covers the
  predictor-side draws only. In exploratory analysis E3, one alternate data-side draw moved |U| by
  a median of about 4.5 filed standard deviations, and by up to about 27, in the cells with a
  nonzero filed SD. No within-domain ordering of |U| changed (`exploratory-plan.md` §5)."

---

## 4. §5.3 H2 — balanced sign prediction (confirmatory) — Figure F4

**Decision order in code** (`confirm._h2_verdict`, confirm.py:408-419). The code order and the
prereg order (pr:986-993) agree.

1. `n_resolvable` < 12 **or** fewer than 2 scored domains → `underpowered` (413-414);
2. ≥ 2 scored domains with `ci.lo` ≤ 0.5 → `falsified` (415-416);
3. every scored domain has `ba` ≥ 0.75 → `pass` (417-418);
4. otherwise → `not_supported` (419).

Before the verdict, each domain gets a status (confirm.py:437-464; the scorecard's H2 "Status"
column, scorecard.py:951-976), checked in this order since `456537e` (ruling A4):

- `excluded (edge)`, checked first: the resolvable cells all have one true sign, or none is
  resolvable (confirm.py:447-450);
- `untestable after G3`, the one-sided exclusion: the filed predictions over the domain's grid
  cells are all one class (confirm.py:451-453). The code stores the reason `one_sided`; the
  scorecard prints the prereg's words (pr:1234; scorecard.py:954-958);
- `scored` (not excluded and ≥ 6 resolvable cells);
- `not scored (< 6 resolvable)`;
- `no cell`.

*Why the order matters only for the printed reason:* either rule excludes the domain, so the
verdict is the same whichever is checked first. The order decides which reason is reported when
both apply. The edge rule is the older, unconditional one, and 04 §7.3 item 1 says "the existing
rules apply first and unchanged" (04-evaluation.md:1050).

The states are `H2Verdict = Literal["underpowered", "falsified", "pass", "not_supported"]`
(confirm.py:142).

**T-H2-1 · underpowered** (step 1). Pick the clause by which trigger holds. Use both, joined by
"and", if both hold.
> H2 is underpowered: {{clause}}. It is reported as underpowered, never as support, and no
> sign-accuracy claim is made (prereg §5 H2; Figure F4).

- clause (a) [`h2.n_resolvable` < 12]: "only {{h2.n_resolvable}} of the 24 cells are
  sign-resolvable, fewer than the pre-registered 12"
- clause (b) [`◆h2.n_scored` < 2]: "{{◆h2.n_scored}} domain(s) are scored ({{h2.scored}}), fewer
  than the 2 that the pre-registration requires"
- **Mandatory caveat:** "H2 was expected to be declared underpowered unless benefits are about 3
  points or more in most cells of at least two domains (prereg §10.6). The per-cell standard
  errors of Δ (`delta_se`, Appendix B) are reported against the planned 0.9–1.5-point envelope
  (outline §4, B7)."

**T-H2-2 · falsified** (step 2).
> H2 is falsified: in {{◆h2.fals_domains}}, {{◆h2.fals_domains|count}} of the {{◆h2.n_scored}}
> scored domains, the 95% CI of the balanced sign accuracy has its lower bound at or below
> chance (0.5). Balanced accuracies: {{list: "domain {{h2.ba[d]}} [{{h2.ci[d].lo}},
> {{h2.ci[d].hi}}]" over h2.scored}} (Figure F4).

- *[if some d in `◆h2.fals_domains` has `h2.ba[d]` ≥ 0.75]* — "In {{d}}, the point estimate reaches
  0.75 but the interval still reaches down to 0.5. The pre-registered order checks falsification
  before pass, so this counts toward falsification (04 §7.3)."

**T-H2-3 · pass** (step 3).
> H2 passes: in each of the {{◆h2.n_scored}} scored domains ({{h2.scored}}), the balanced sign
> accuracy over sign-resolvable cells reaches 0.75: {{list: "domain {{h2.ba[d]}}
> [{{h2.ci[d].lo}}, {{h2.ci[d].hi}}]"}}. {{h2.n_resolvable}} of the 24 cells are sign-resolvable
> (Figure F4).

- **Mandatory caveat:** "H2 tests a relative, within-domain sign rule: a cell is predicted
  positive iff its unstable fraction f is at least its domain's median θ\*_dom, which was frozen
  from the filed predictions alone. It does not test the theory's absolute μ = 1 boundary, which
  every primary cell exceeds at initialisation (prereg §5 H2). f divides |U| by the mode
  dimension, so, unlike |U|, it is not a dimension ordering by construction."
- *[if `◆h2.n_scored` < 3]* — "The pass rests on {{◆h2.n_scored}} scored domains. {{per-domain
  status sentences below for the others}}"

**T-H2-4 · not_supported** (step 4).
> H2 is not supported: fewer than 2 scored domains have a CI lower bound at or below 0.5, and
> the balanced accuracy is below 0.75 in {{◆h2.below_domains}}. Balanced accuracies: {{list:
> "domain {{h2.ba[d]}} [{{h2.ci[d].lo}}, {{h2.ci[d].hi}}]" over h2.scored}}. This is reported as
> no support, never as falsification (04 §7.3; Figure F4).

**Per-domain status sentences**, appended to every H2 state for each domain that is not
`scored`, in domain order. 04 §7.3 requires the verdict to be reported with the number of scored
domains and the name of each excluded one.

- **T-H2-s1** `excluded (edge)`: "In {{domain}}, the resolvable cells all have the same true sign,
  or none is resolvable, so balanced accuracy is undefined and the domain is excluded (edge
  rule)." When the edge rule and the one-sided exclusion both apply, this sentence is the one
  used: the code checks the edge rule first, as 04 §7.3 does.
- **T-H2-s2** `untestable after G3`: "In {{domain}}, the filed predictions over its grid cells
  are all one class, so it is excluded as untestable after gate 3 (outcome-blind rule)." This
  state is not expected: amendment 1 recorded no one-class domain.
- **T-H2-s3** `not scored (< 6 resolvable)`: "{{domain}} has {{◆h2.res[d]}} resolvable cells,
  fewer than 6, so it is not scored. Its balanced accuracy, {{h2.ba[d]}} [{{h2.ci[d].lo}},
  {{h2.ci[d].hi}}], is context and decides nothing."
- **T-H2-s4** `no cell`: not reachable on the 24-cell grid. Stop if it appears.

**Conditional for every H2 state:**
- **C-H2-a** [`h2.mc_fragile[d]` = yes for a scored d]: "In {{d}}, the CI's lower bound is
  Monte-Carlo-fragile (band [{{h2.band[d].lo}}, {{h2.band[d].hi}}] straddles 0.5). The verdict
  stands as computed (RD-B2)."
- **C-H2-b** [`◆h2.as_filed[d]` for some d]: "In {{d}}, the filed predictions are two-sided over
  the domain's grid cells, but every resolvable cell carries one predicted class, so the domain
  is scored as filed: balanced accuracy 0.5, CI {0.5}. It cannot pass and counts toward
  falsification (prereg §5 H2, computed-list item 4)."
- **C-H2-c** (mandatory, every state except T-H2-1): "In exploratory analysis E3, one alternate
  data-side draw changed no H2 class once θ\* was re-derived. Against the filed θ\*, it moved one
  cell, `pendigits__b2`, the time-series median cell, whose f equals θ\*_ts by the median rule.
  Like `jannis__b3` in tabular, it is a knife-edge cell by construction (`exploratory-plan.md`
  §5)."

---

## 5. §5.4 H4 — the mediator chain, and the anchor qualifier — Figures F5 and F8

**Decision order in code.**

- **Per-domain links:** `_link` (secondary.py:707-721) returns, in order: `undefined` if ρ is
  NaN; `fails` if ρ < 0.4; `undefined` if the CI has no defined replicate; `fails` if the lower
  bound is ≤ 0; `holds` if ρ ≥ 0.7; otherwise `indeterminate`.
- **Mediation:** `_mediation` (secondary.py:724-734) returns, in order: `undefined` if
  ρ(|U|, d) **or** ρ(slope, d) is NaN; `uninformative` if |ρ(|U|, d)| < 0.1; then `holds` or
  `fails`. (The code calls the count `mu`, as in `rho_mu_d`; the paper text writes |U|.) Since
  `456537e` an undefined ρ(slope, d) is tested before the 0.1 cut, as RD-B7 reads it (X103,
  audit #38). *Why it matters:* before, a domain with |ρ(|U|, d)| < 0.1 and an undefined
  ρ(slope, d) printed `uninformative`, which counts toward H4's pass. It now prints `undefined`.
  No verdict changes: an undefined ρ(slope, d) means a constant slope, so L1 is undefined in that
  domain too, and H4 cannot pass either way.
- **Localizing calls** (secondary.py:769-776): `scoping_null` if L1 fails; else `mechanism_null`
  if L1 holds and L2 fails; else none.
- **The verdict** (secondary.py:787-796): `pass` if L1 holds in all 3 domains and mediation holds
  or is uninformative in all 3; else `scoping_null` if any domain has it; else `mechanism_null`
  if any domain has it; else `not_supported`.

The states are `H4Verdict = Literal["pass", "scoping_null", "mechanism_null", "not_supported"]`
(secondary.py:191).

**T-H4-d · one sentence per domain (mandatory, in domain order).** State words: `holds` →
"holds", `fails` → "fails", `indeterminate` → "is indeterminate", `undefined` → "is undefined",
mediation `uninformative` → "is uninformative (|ρ(|U|, d)| < 0.1, so it holds automatically)",
mediation `undefined` → "is undefined (ρ(|U|, d) or ρ(slope, d) is undefined)".
> In {{domain}}, L1 {{h4.l1[d]}} (ρ(|U|, early-rank slope) = {{h4.l1_rho[d]}}, 95% CI
> [{{h4.l1_ci[d].lo}}, {{h4.l1_ci[d].hi}}]), L2 {{h4.l2[d]}} (ρ(slope, d) = {{h4.l2_rho[d]}},
> CI [{{h4.l2_ci[d].lo}}, {{h4.l2_ci[d].hi}}]), and the mediation inequality
> {{h4.mediation[d]}} (|ρ(slope, d)| − |ρ(|U|, d)| = {{h4.mediation_gap[d]}}, CI
> [{{h4.mediation_gap_ci[d].lo}}, {{h4.mediation_gap_ci[d].hi}}]; ρ(|U|, d) = {{h4.rho_mu_d[d]}}).
> The signs of ρ(|U|, d) and ρ(slope, d) {{agree | disagree | cannot be compared}}.

(`h4.sign_agree[d]`: yes → agree, no → disagree, — → cannot be compared.)

**T-H4-1 · pass.**
> H4 passes: |U| ranks the realized early-rank slope with ρ ≥ 0.7 and a CI lower bound above 0 in
> all three domains, and in every domain the realized trajectory ranks d at least as well as |U|
> does, within 0.1, or the comparison is uninformative (Figure F5).

- *[if any `h4.localizing[d]` = mechanism_null]* — "The pass does not read L2. In
  {{list: d with mechanism_null}}, L1 holds but L2 fails, which is that domain's mechanism-level
  null; it is reported under the tree's second row (§9)." **See D: B2.** The code reads RD-B7 as
  allowing this combination, while the pre-registered H4 text lists it as a falsifier.

**T-H4-2 · scoping_null.**
> H4 returns a theory-scoping null: in {{list: d with localizing = scoping_null}}, L1 fails
> ({{per domain: "ρ = {{h4.l1_rho[d]}} below 0.4" | "CI lower bound {{h4.l1_ci[d].lo}} at or
> below 0"}}), so the initialisation-time count |U| does not rank realized early collapse there
> (Figure F5).

- *[if any domain is also mechanism_null]* — "In {{list}}, L1 holds and L2 fails: a mechanism-level
  null there."
- **Mandatory caveat (threats C1 and C6):** "This design cannot tell 'the initialisation-time
  estimator is the wrong instrument here' from 'the theory does not transport here'. The paper
  states both readings. The counts were also computed on data that only loosely satisfies the
  theory's decoupling assumption (decoupling residuals 0.031–0.36 on the primary rows, filed at
  P0 in `prereg/predictions-v1.csv`, column `decoupling_residual`)."
- Whether this becomes tree row 1 depends on anchor OK (T-A-*, §9).

**T-H4-3 · mechanism_null.**
> H4 returns a mechanism-level null: in {{list: d with localizing = mechanism_null}}, L1 holds
> (ρ(|U|, slope) = {{h4.l1_rho[d]}}) but L2 fails (ρ(slope, d) = {{h4.l2_rho[d]}}, CI
> [{{h4.l2_ci[d].lo}}, {{h4.l2_ci[d].hi}}]). There, |U| predicts realized early collapse, but early
> collapse does not rank the benefit (Figure F5).

- *[if L1 does not hold in all 3 domains]* — "L1 does not hold in {{list: other domains with their
  L1 state}}, so this null is scoped to {{list}}." **Resolved (C2; `branch-map-v2.md` B4):** the
  mechanism-level null is a per-domain clause. The study-level sentence is used only when L1 holds
  in all three domains, and then only in §6, not here.

**T-H4-4 · not_supported.** Exactly one clause applies.
> H4 is not supported: {{clause}} (Figure F5).

- clause (a) [`◆h4.not_holding` ≠ none]: "L1 is {{state}} in {{◆h4.not_holding}}, so it does not
  hold in all three domains, and no domain has a localizing null"
- clause (b) [L1 holds in all 3 and `◆h4.med_failing` ≠ none]: "L1 holds in all three domains,
  but the mediation inequality {{fails | is undefined}} in {{◆h4.med_failing}}"

**Conditional for every H4 state:**
- **C-H4-a** [`h4.mu_beats_trajectory` = yes]: "Exploratory flag: at least two domains are
  informative, and in every one of them |U| ranks d better than the realized trajectory does, by
  more than 0.1 (the mediation inequality fails). That contradicts the mediation account itself
  (prereg §5 H4). It is reported and decides nothing." (secondary.py:777-778)
- **C-H4-b** [`h4.mc_fragile[l1][d]` or `[l2][d]` = yes]: "The {{L1|L2}} lower bound in {{d}} is
  Monte-Carlo-fragile. The call stands as computed (RD-B2)."
- **C-H4-c** [`h4.incomplete` ≠ none]: "{{h4.incomplete}} {{is|are}} not ranked (RD-B4)."
- **C-H4-d** (mandatory): "The rank mediators are instruments with their own failure modes:
  effective rank can rise while a representation degrades (threat C5). Each link verdict
  inherits them."

### 5.1 Anchor OK (05 §8.1; closure Q5; RD-B10)

The scorecard has four anchor states (scorecard.py:566-591; secondary.py:830-860):

1. **refused** (no b1-anchor rows): the scorecard exits. Stop (§0.6).
2. `anchor` is None → **not evaluable**.
3. `anchor.ok` = yes.
4. `anchor.ok` = no.

**T-A-1 · not evaluable.**
> Anchor OK is not evaluable: {{anchor_notes}}. The tree's theory-scoping row therefore cannot
> hold (RD-B10; Figure F8).

**T-A-2 · ok.**
> Both anchor cells' early-rank-slope 95% CIs lie above 0: `cifar100__b1`
> [{{anchor.ci[cifar100__b1].lo}}, {{anchor.ci[cifar100__b1].hi}}] and `cifar100__b3`
> [{{anchor.ci[cifar100__b3].lo}}, {{anchor.ci[cifar100__b3].hi}}]. Anchor OK holds (Figures F5
> and F8).

- *[if `anchor_notes` names the b3 anchor as dropped]* — replace the b3 clause with "the b3 anchor
  was dropped by ladder item 1, so the b1 anchor alone decides (prereg §5 H4)".

**T-A-3 · not ok.**
> Anchor OK does not hold: the early-rank-slope CI of {{list: anchor cells whose ci.lo ≤ 0}}
> reaches 0 or below ({{CIs}}). The tree's theory-scoping row therefore cannot hold, even where L1
> fails (RD-B10; Figure F8).

**Mandatory clauses with every anchor state:**
- **C-A-a:** "With three seeds and 10,000 replicates, each anchor's lower bound is the smallest
  of its three seed slopes (digest B T12), so anchor OK amounts to all three seeds' slopes being
  positive."
- **C-A-b** [`anchor.mc_fragile[cell]` = yes]: the MC-fragile clause (RD-B2).
- **C-A-c · what anchor OK means (mandatory; resolved by ruling C4, provisional).** The texts
  disagreed. The scorecard's docstring at `5b64eab` (scorecard.py:53-56), experiment-design §9
  ("anchor cell proves our code is sound") and research-question §5 say a passing anchor rules
  out the code as the cause of an L1 failure. Outline §4 B3, Methods §4.1.1 and `figures.md`
  (F5, F8) say it does not. The ruling takes the narrower reading, and since `456537e` the
  docstring does too (scorecard.py:53-59). The scorecard's printed note for a failed or
  unevaluable anchor still reads "the anchors do not vouch for the code (05:1321)"
  (scorecard.py:904-910); that is consistent with the ruling, and is not paper text.
  - With T-A-2: "A passing anchor makes an implementation fault less likely as the cause of an L1
    failure, but it does not rule one out. The evidence that the code implements the theory's
    specification is the oracle comparison against the released code and the clean-room
    re-implementations (Appendix D)."
  - With T-A-1 or T-A-3: "The anchor therefore does not make an implementation fault less likely.
    The evidence for the implementation rests on the oracle comparison and the clean-room
    re-implementations alone (Appendix D)."

---

## 6. §5.5 H3 — factorization and the backbone ordering — Figure F6

**Decision order in code** (`secondary._h3_verdict`, secondary.py:482-501). Comparisons go
through the RD-B9 tie helpers; counts are exact.

1. `interaction_dominated`, or (`◆h3.n_mismatch` ≥ 2 and H1 = pass) → `falsified` (494-495);
2. every component ≤ 0 → `not_estimable` (496-498);
3. `share` ≥ 0.60 and `◆h3.n_match` ≥ 2 → `pass` (499-500);
4. otherwise → `not_supported` (501).

The states are `H3Verdict = Literal["pass", "falsified", "not_estimable", "not_supported"]`
(secondary.py:190). **See D: B1.** The pre-registration's Q5 gloss makes "not estimable"
unconditional when every component is ≤ 0. The code checks falsification first, as RD-B6
(amendment 1) reads it.

**T-H3-1 · falsified.** Pick the clause by which condition holds. Use both, joined by "and", if
both hold.
> H3 is falsified: {{clause}} (Figure F6).

- clause (a) [`h3.interaction_dominated`; tree row 6 holds]: "the benefit grid is
  interaction-dominated: the backbone × dataset interaction component, σ²_BC =
  {{h3.components[sigma2_bc]}}, exceeds the two main effects combined (σ²_B =
  {{h3.components[sigma2_b]}}, σ²_D = {{h3.components[sigma2_d]}}), and the main-effect share
  is {{h3.share}} (95% CI [{{h3.share_ci.lo}}, {{h3.share_ci.hi}}]). Our filed counts are, to
  within 0.2 % of their variance, additive in log across dataset and backbone (§4.2.4), so they
  cannot follow a benefit grid dominated by interactions. The count in general can, so this is a
  property of our initialisation, not of the theory" (r2 W4; the old wording, "a factorized μ
  cannot predict an interaction pattern", claimed it for the theory)
- clause (b) [not (a), or both; the scorecard's note "H3 is falsified by its ordering clause"]:
  "H1 passes, but the fitted backbone main-effect order differs from the predictor-side order of
  T_b (the convolutional network, then the MLP-Mixer, then the Transformer; `b2 > b3 > b1`) in
  {{◆h3.n_mismatch}} of 3 domains ({{list}}). In the pre-registration's words, μ predicts, but
  not through its claimed factorization"

**T-H3-2 · not_estimable.**
> H3 is not estimable: after negative components are set to 0, all three variance components are
> 0 (raw: σ²_B = {{h3.raw[sigma2_b]}}, σ²_D = {{h3.raw[sigma2_d]}}, σ²_BC =
> {{h3.raw[sigma2_bc]}}), so there is no non-seed variance to share out, and the ordering clause
> does not falsify (prereg §5 H3; Figure F6).

**T-H3-3 · pass.**
> H3 passes: main effects account for {{h3.share}} of the non-seed variance (95% CI
> [{{h3.share_ci.lo}}, {{h3.share_ci.hi}}]), at or above the pre-registered 0.60, and the fitted
> backbone order matches T_b's in {{◆h3.n_match}} of 3 domains ({{list}}) (Figure F6).

**T-H3-4 · not_supported.** Pick the clause by which condition holds. Use both, joined by "and",
if both hold.
> H3 is not supported: {{clause}} (Figure F6).

- clause (a) [`h3.share` < 0.60]: "main effects account for {{h3.share}} of the non-seed variance
  (95% CI [{{h3.share_ci.lo}}, {{h3.share_ci.hi}}]), below 0.60"
- clause (b) [`◆h3.n_match` < 2]: "the backbone order matches T_b's in only {{◆h3.n_match}} of 3
  domains"
- *[if `◆h3.n_mismatch` ≥ 2 and H1 ≠ pass]* append — "The order mismatches in {{list}} do not
  falsify H3, because the ordering clause applies only while H1 passes (prereg §5 H3)."

**Clauses for every H3 state:**
- **C-H3-a** (mandatory): "Components: σ²_B = {{h3.components[sigma2_b]}}, σ²_D =
  {{h3.components[sigma2_d]}}, σ²_BC = {{h3.components[sigma2_bc]}} (zeroed: {{h3.zeroed}}),
  with v̄ = {{h3.v_bar}} as the known within-cell error. Shares: backbone
  {{h3.shares[sigma2_b]}}, dataset {{h3.shares[sigma2_d]}}, interaction {{h3.shares[sigma2_bc]}}
  (2,000-replicate bootstrap CIs in F6). Inference is conditional on the grid's 8 datasets
  (prereg §5 H3)."
- **C-H3-b** (mandatory): "H3b per domain: {{list: "domain match|mismatch|undefined"}}. An
  undefined order counts as neither a match nor a mismatch. Two backbone effects within 10⁻⁹ of
  each other are a tie, and a tie counts as a mismatch." (The 10⁻⁹ tolerance is an as-implemented
  rule, #29: the pre-registration says only that exact ties are a mismatch. T-AI-1 discloses it.)
- **C-H3-c** [`h3.incomplete` or `h3.degenerate` ≠ none]: "{{list}} {{is|are}} left out of the
  mean squares, so the layout is unbalanced, and the components use Henderson's method III with
  k_B = {{h3.coef_b}} and k_D = {{h3.coef_d}} (RD-B4)."
- **C-H3-d** [`h3.discarded_replicates` > 0 or `h3.undefined_share_replicates` > 0]:
  "{{h3.discarded_replicates}} of 2,000 replicates were discarded (a cell with no d scale), and
  {{h3.undefined_share_replicates}} had every component 0."
- **C-H3-e** (mandatory): "H3 is secondary and cannot rescue a failed confirmatory family (04
  §7.7)."

---

## 7. §5.6 H5 — the count against the trivial controls — Figure F7

**Decision order in code** (robustness.py:440-445). The two decisive comparisons are
`_falsifies` (bound ≤ 0) and `_clears` (Δρ̂ ≥ 0.10 and bound > 0) (robustness.py:296-304).

1. some control's `bound` ≤ 0 → `falsified`;
2. every control clears → `pass`;
3. otherwise → `not_supported`.

An undefined (NaN) comparison meets neither, so it can only end in `not_supported`, or in
`falsified` through another control (prereg pr:1173-1183). The states are
`Verdict = Literal["pass", "falsified", "not_supported"]` (robustness.py:153). H5 compares |U|,
the statistic the code calls `mu` (`unstable_count`), with each control.

**Control names** (fixed; printed "control C1" … "control C6" in every sentence, §0.3): C1
dataset size (log₁₀ n_train); C2 spectral-decay slope; C3 intrinsic dimension (the MST log-log
slope m); C4 data-side-only μ; C5 predictor-side-only μ; C6 one-epoch RankMe slope.

**T-H5-c · one sentence per control (mandatory, C1 to C6).** State words: `bound` ≤ 0 → "|U| is
not shown to beat it"; clears → "cleared"; neither, with defined numbers → "not cleared
(margin)"; `delta_rho` or `bound` `undefined` → "undefined (no domain defined)".
> {{name}} (control {{Ck}}): Δρ̂ = {{h5.delta_rho[Ck]}}, one-sided 90% lower bound
> {{h5.bound[Ck]}}; {{state word}}.

**T-H5-1 · falsified.**
> H5 is falsified: against {{◆deciding_controls}}, the paired-bootstrap one-sided 90% lower bound
> of Δρ = ρ_pooled(|U|) − |ρ_pooled(control)| is at or below 0, so |U| is not shown to beat
> {{it|them}} (Figure F7).

- *[if C6 ∈ `◆deciding_controls`]* — "The one-epoch diagnostic (control C6) ranks benefit as well
  as |U| or better (Δρ̂ = {{h5.delta_rho[C6]}}, one-sided 90% lower bound {{h5.bound[C6]}}): |U|
  is not shown to beat it. By the pre-registration, this one-epoch parity removes the 'before any
  training' headline, and the paper leads with the mediator chain and theory scoping (prereg §5
  H5)." *Why "as well … or better", never "tie":* a bound at or below 0 covers both a tie and a
  control that is ahead, and Δρ̂'s sign says which. The scorecard's row-4 label prints "ties" for
  control C6 in both cases (05 Flag 24); the paper does not copy it.
- *[if C6 ∉ `◆deciding_controls`]* — "The one-epoch diagnostic (control C6) is not among them, so
  this is not the one-epoch parity the pre-registration names. |U|'s value beyond
  {{◆deciding_controls}} is not established." (Resolved by ruling B3; `branch-map-v2.md` B2.)

**T-H5-2 · pass.**
> H5 passes: against every control, the pooled within-domain rank correlation of |U| is ahead by
> at least 0.10, with a one-sided 90% lower bound above 0 (Figure F7).

- **Mandatory caveat** (r2 W1, ruling): "A product of the two dimension counts could beat each one
  alone, so an H5 pass against controls C4 and C5 does not separate stability from dimension.
  Within every domain |U| orders no pair of cells oppositely to their mode dimension (§5.2), and
  exploratory analysis E1 compares |U| with that product directly (§8 of this template; Appendix C)."

**T-H5-3 · not_supported.**
> H5 is not supported: no control's lower bound is at or below 0, but |U| does not clear
> {{◆deciding_controls}} by the pre-registered margin, or that comparison is undefined
> (Figure F7).

- *[if C6 ∈ `◆deciding_controls`]* — "|U| is ahead of the one-epoch diagnostic (control C6), with a
  lower bound above 0, but by less than the margin. That is not the parity the pre-registration
  names, so the 'before any training' headline is not withdrawn on this ground." (Resolved by
  ruling B3; `branch-map-v2.md` B2 and §8 Q2, approved 2026-11-30.)

**Clauses for every H5 state:**
- **C-H5-a** [`h5.dropped[C4]` contains audio; expected to fire]: "Control C4 is 1,024 in every
  audio cell, so its Spearman there is undefined. The audio domain is dropped from both sides of
  the comparison of |U| with control C4, which becomes (9 ρ_TS + 9 ρ_TAB)/18 (prereg §8)." For any
  other non-empty `h5.dropped[Ck]`: "For control {{Ck}}, {{h5.dropped[Ck]}} is dropped from both
  sides of the comparison."
- **C-H5-b** (mandatory): "Controls C1–C4 are dataset-level, so they tie across a dataset's three
  backbones and are limited by ties within a domain by construction. Control C5 is the comparison
  on μ's predictor-side axis."
- **C-H5-c** [C4 or C5 ∈ `◆deciding_controls`]: "Within a domain, the ranking of |U| is already
  close to the product of controls C4 and C5 (ρ(count, C4 × C5) = 1.000, 0.956 and 1.000 at P0;
  prereg §8). The pre-registration names this as the likely reason for failing against either."
- **C-H5-d** [`h5.discarded_replicates[Ck]` > 0]: "{{n}} of 10,000 replicates had no defined
  domain for control {{Ck}} and were discarded."
- **C-H5-e** [`h5.mc_fragile[Ck]` = yes]: "The lower bound for control {{Ck}} is
  Monte-Carlo-fragile (band [{{h5.band[Ck].lo}}, {{h5.band[Ck].hi}}] straddles 0). The verdict
  stands as computed (RD-B2)."
- **C-H5-f** (mandatory): "H5 is secondary (04 §7.7)."

---

## 8. Secondary, exploratory and context outputs

These go in Appendix C, which has no generated figure yet.

**The global gate (secondary, demoted; robustness.py:487-519).**
- **T-GG-1** [`global_gate.passed` = yes]: "The demoted global gate is met: the Spearman of |U|
  with d over all complete grid cells, across domains, is ρ_global = {{global_gate.rho_global}},
  at or above 0.7."
- **T-GG-2** [`passed` = no and `rho_global` defined]: "The demoted global gate is not met:
  ρ_global = {{global_gate.rho_global}}, below 0.7."
- **T-GG-3** [`rho_global` undefined]: "ρ_global is undefined, so the demoted global gate is not
  met."
- Mandatory with each, in order:
  - *[`r_hat` ≠ —]* — "Its disattenuated companion is {{global_gate.rho_dis}}, with split-half
    reliability R̂ = {{global_gate.r_hat}} from the 30 pinned seed splits (1P+3S | 2P+2S). The
    two halves differ in arm composition, while the Spearman–Brown correction assumes equivalent
    halves (04 §7.6, the unequal-half caveat)."
  - *[`r_hat` = —]* — "R̂ ≤ 0, so the disattenuated companion is not estimable."
  - *[`flagged` = yes]* — "|ρ_dis| > 1 is reported as is and flagged."
  - *[`discarded_splits` > 0]* — "{{global_gate.discarded_splits}} of 30 splits were discarded."
  - Always: "The gate never falsifies the headline on its own (prereg §10.6)."

**`frac_unstable_eq` (exploratory; RD-B8).**
- **T-FE-1** (mandatory): "Exploratory, added after P0 and before any benefit existed:
  frac_unstable_eq, the unstable fraction at the theory's equilibrium predictor scale, has
  Spearman ρ with d of {{frac_eq.rho[ts]}} (time series), {{frac_eq.rho[audio]}} (audio) and
  {{frac_eq.rho[tab]}} (tabular), pooled {{frac_eq.pooled}} (95% CI [{{frac_eq.ci[pooled].lo}},
  {{frac_eq.ci[pooled].hi}}]). It has no threshold and no verdict, enters no H1–H5 decision and
  is never promoted (prereg §10.6)."

**The realized unstable-mode count (pre-listed secondary; prereg §10.5; A2).** The scorecard's
section "Realized unstable-mode count (pre-listed secondary; reported, never promoted)" prints, per
cell, the filed |U| beside three realized counts, each the mean over the cell's three Arm P seeds;
`predictors.csv` carries the same columns. *Why it is reported:* |U| is the theory's count at
initialisation, and the realized count is its in-training counterpart, the number of directions of
the representation whose scale actually grew (Methods §4.5.4, Eq. 19). The pre-registration lists
it so that a reader can see how far the two agree. It has no threshold, so it decides nothing.
- **T-RC-1** (mandatory): "The realized unstable-mode count, the number of directions of the
  centred embedding spectrum whose singular value at epoch t exceeds κ times its value at
  initialisation, both sorted in descending order (Eq. 19), averaged over each cell's three Arm P
  seeds, is reported per cell in Appendix C
  for κ = 1 at the end of epoch 5, the pre-listed count, and for its two pre-listed secondaries,
  κ = 2 at epoch 5 and κ = 1 at epoch 2 (prereg §10.5). It is reported and never promoted: it
  enters no verdict."
  - *[if some cell prints `—` in a realized column]* — append "In {{list: "cell_id (column)"}},
    a seed's count is undefined (its run stopped before epoch t, or a spectrum is non-finite), so
    the cell's mean is not formed."
  - **Mandatory (N4):** "The code also computes κ = 2 at epoch 2, a combination the
    pre-registration did not list. It is not reported here; any later report of it is
    exploratory."

**Exploratory analysis E1: |U| against the mode dimension (`exploratory-plan.md` §3).** The
reading rule is V4's, copied here so that the sentence is fixed before the data. The `{{e1.…}}`
fields come from E1's script (owner V4), which must first reproduce H5's Δρ̂ and bounds bit for
bit. It prints Δρ̂_E1, its one-sided 90% lower bound and ρ_pooled(n_modes) with its 95% CI;
none of these is in `scorecard.md`.
**Clarification, 2026-12-03, before any result** (`exploratory-plan.md` §3, the note of that
date after the reading rule). Which cells an H5 replicate holds does not depend on d. In a
replicate whose audio pick is one dataset twice and whose tabular pick lacks helena or jannis,
|U| and `n_modes` rank the cells identically in every domain, so Δρ*_E1 ≤ 0 there whatever d
is. That is about a quarter of H5's replicates: 15/54 expected, and 2,712 of 10,000 measured on
the complete grid before any result. It stays about a quarter or more in every incomplete-cell
layout checked. So the one-sided lower bound is ≤ 0 for every benefit outcome. T-E1-1 and T-E1-3
cannot be reached on this grid, by the P0 facts and H5's resampling layout, not by the data:
T-E1-3 would need all 10,000 replicates discarded. The reading is T-E1-2, or T-E1-4. The statistic
and the reading rule are unchanged, and the paper reports Exploratory analysis E1 as structurally
uninformative about separation. The run's own count is `{{e1.structural_concordant_replicates}}`
(E1's script, `docs/paper/exploratory/e1/e1.py`, approved at `18fe632` on branch `explore/e1`).
The template used is the one the field `e1.template` names (`T-E1-1` … `T-E1-4`; e1.py:121-126
and 319 at `18fe632`); the bracketed conditions below are the rule that field encodes. The
numbers are printed by §0.4's rule for the exploratory analyses.
- **T-E1-1** [`e1.template` = `T-E1-1`: Δρ̂_E1 ≥ 0.10 and lower bound > 0] (structurally
  unreachable on this grid; see the clarification): "Exploratory analysis E1: Δρ̂_E1 =
  {{e1.delta}}, one-sided 90% lower bound {{e1.bound}}. On this grid the filed count ranked
  benefit beyond what n_data · n_pred explains. On the complete grid this outcome needs exact
  ties in d, or a grid that lost time-series weight (`exploratory-plan.md` §3). It is
  exploratory, is never promoted and changes no verdict."
- **T-E1-2** [`e1.template` = `T-E1-2`: lower bound ≤ 0]: "Exploratory analysis E1: Δρ̂_E1 = {{e1.delta}}, one-sided 90%
  lower bound {{e1.bound}}. The count's ranking of benefit is not separable from the dimension
  product, so any H1 or H5 success is equally explained by dimension."
  - **Mandatory with T-E1-2** (the clarification of 2026-12-03): "This reading was fixed before
    any benefit existed: in {{e1.structural_concordant_replicates}} of H5's 10,000 replicates,
    |U| and the mode dimension order the cells identically within every domain, so the lower
    bound cannot exceed 0 whatever the benefits. Exploratory analysis E1 therefore cannot show
    separation on this grid; it is reported, and it decides nothing." The count is printed with a
    comma between thousands, like "10,000". If `e1.structural_concordant_replicates` −
    `e1.discarded_replicates` < 1,001, the inference does not follow: stop (§0.6).
- **T-E1-3** [`e1.template` = `T-E1-3`: otherwise, defined] (structurally unreachable on this
  grid; see the clarification): "Exploratory analysis E1: Δρ̂_E1 = {{e1.delta}}, one-sided 90%
  lower bound {{e1.bound}}. The count is not separated from the dimension product, which gives no
  support for content beyond dimension. This is not a partial pass."
- **T-E1-4** [`e1.template` = `T-E1-4`: no defined domain]: "Exploratory analysis E1 is undefined: {{e1.reason}}."
- Mandatory with each: "ρ_pooled(n_modes) = {{e1.rho_modes}} (95% CI [{{e1.ci.lo}},
  {{e1.ci.hi}}]). Before any result, the filed predictions fixed that on the complete grid, without
  exact ties in d, Δρ̂_E1 cannot exceed 0.096 (`exploratory-plan.md` §3)."

**Exploratory analysis E2: where e\* sits, and whether L2 and control C6 ride on it
(`exploratory-plan.md` §4).** The reading rule is §4.2's, copied here with its 0.10 margin so
that the sentences are fixed before the data. The `{{e2.…}}` fields come from its script,
`docs/paper/exploratory/e2/e2.py` (approved at `39e5c92` on branch `explore/e2`; its README says
how to run it). It is run once, on the CPU, after the final scorecard has written `benefit.csv`
and `predictors.csv`, and the sha256 of its `digest.txt` goes in §11, with its `inputs` map. Before it reads any
Δ_fix, it must reproduce the scorecard's H4 L2 and ρ(|U|, d) per domain, and H5's Δρ̂ for
control C6 with its paired drop, bit for bit. If that check or an input check fails, it exits
non-zero and writes nothing: no Exploratory analysis E2 sentence is then filled, and the exit
code goes in §11.
- **Fields.** `{{e2.path}}` is the key path `path` in the script's `e2_summary.json`, for
  example `{{e2.e2b.pooled.delta_c6}}`; `[d]` is a domain key, as in §0.3. The keys and states
  below are those of `e2.py` at `39e5c92`, checked on 2026-12-03 before any result. A run from any
  other version of `e2.py` is a stop (§0.6), and §11 records the commit. Each number is printed by
  §0.4's rule for the exploratory analyses (4 dp, `undefined` for null, counts as integers), and
  each state is read from its `code` field, never from a printed number.
- **States.** Exploratory analysis E2b's states are the script's reading codes: `ge_margin`
  (δ ≥ 0.10), `within` (strictly between −0.10 and 0.10), `le_minus_margin` (δ ≤ −0.10) and
  `undefined`. Ties within 10⁻⁹ are settled by `stats.at_least` and `stats.at_most` (RD-B9). The
  script also writes each reading's sentence, as `text`. The sentences below are the plan's; they
  differ from `text` only in typography, in naming control C6 (§0.3) and, for `undefined`, in the
  opening.
- **Tables.** The e\* table (`e2a_runs.csv`, `e2a_cells.csv`), Exploratory analysis E2b's
  per-cell values (`e2b_cells.csv`), and its per-domain Spearman of |U| and of control C6 on both
  endpoints, with n per domain (`e2.e2b.per_domain[d]`), go in Appendix C.
  None of these is in `scorecard.md`.
- **Placement.** When tree row 2 or row 4 fires (§9), the Exploratory analysis E2b sentences are
  also reported beside that row, labelled exploratory. H4's and H5's verdicts stand as computed
  (`exploratory-plan.md` §4.2).
- **T-E2-1** (mandatory, first): "Exploratory analysis E2a: Arm P's primary checkpoint e\* is
  inside or at the end of warm-up (e\* ≤ W_ep) in {{e2.e2a.jepa.n_early}} of
  {{e2.e2a.jepa.n_runs}} Arm P runs. {{e2.e2a.jepa.n_cells_any_early}} of the
  {{e2.e2a.jepa.n_cells}} cells have at least one such seed, and
  {{e2.e2a.jepa.n_cells_all_early}} have all three. For Arm S, whose e\* is the epoch of the best
  validation accuracy, the counts are {{e2.e2a.sup.n_early}} of {{e2.e2a.sup.n_runs}} runs,
  {{e2.e2a.sup.n_cells_any_early}} cells with at least one such seed and
  {{e2.e2a.sup.n_cells_all_early}} with all five. The e\* table (Appendix C) contains no benefit
  and no μ. It is an engineering fact about the stopping rule, so it has no reading rule."
  - *[if `e2.e2a.jepa.n_e_star_undefined` or `e2.e2a.sup.n_e_star_undefined` > 0]* — append
    "{{e2.e2a.jepa.n_e_star_undefined}} Arm P and {{e2.e2a.sup.n_e_star_undefined}} Arm S run(s)
    diverged before any validation improvement and have no e\*; they count among the runs but
    never as early."
- **T-E2-2** [`e2.e2b.status` = `not_computable`]: "Exploratory analysis E2b is not computable:
  {{e2.e2b.reason}}." No other Exploratory analysis E2b sentence follows.

**Per-domain sentences of Exploratory analysis E2b** (when `e2.e2b.status` = `computed`; one per
domain, in domain order). The state is `e2.e2b.per_domain[d].reading_l2.code`. T-E2-d1 to d3
open with "Exploratory analysis E2b, {{domain}}: on its {{e2.e2b.per_domain[d].n}} cells in
Exploratory analysis E2b, L2 is {{e2.e2b.per_domain[d].l2_fix}} at the fixed horizon and
{{e2.e2b.per_domain[d].l2_0}} at Arm P seed 0's primary checkpoint, so δ_L2 =
{{e2.e2b.per_domain[d].delta_l2}}." and continue:
- **T-E2-d1** `ge_margin`: "Consistent with the e\* coupling inflating L2 in that domain."
- **T-E2-d2** `within`: "No sign, at this resolution, that the coupling drives L2 there."
- **T-E2-d3** `le_minus_margin`: "The fixed horizon reads a *stronger* link. The coupling does not
  explain L2 there."
- **T-E2-d4** `undefined`, alone: "Exploratory analysis E2b, {{domain}}: on its
  {{e2.e2b.per_domain[d].n}} cells in Exploratory analysis E2b, L2 is undefined on Δ_fix or on Δ_0 in that
  domain."
- Mandatory with each: "In {{e2.e2b.per_domain[d].n_cells_early_any}} of these cells some Arm P
  seed's e\* is inside or at the end of warm-up, and in
  {{e2.e2b.per_domain[d].n_cells_early_s0}} seed 0's is."

**Pooled sentence of Exploratory analysis E2b** (when `e2.e2b.status` = `computed`, after the
per-domain ones). The state is `e2.e2b.pooled.reading_c6.code`. T-E2-3 to T-E2-5 open with
"Exploratory analysis E2b, pooled: H5's statistic Δρ(|U|, control C6), recomputed on Exploratory
analysis E2b's cells, is {{e2.e2b.pooled.delta_rho_fix}} at the fixed horizon and {{e2.e2b.pooled.delta_rho_0}} at Arm P seed 0's primary checkpoint, so
δ_C6 = {{e2.e2b.pooled.delta_c6}}." and continue:
- **T-E2-3** `ge_margin`: "Consistent with the coupling biasing H5's control C6 comparison
  against |U|. This is W3's predicted direction: control C6 looks stronger at the early endpoint."
- **T-E2-4** `within`: "No sign of that bias at this resolution."
- **T-E2-5** `le_minus_margin`: "The opposite: control C6 looks stronger at the fixed horizon."
- **T-E2-6** `undefined`, alone: "Exploratory analysis E2b, pooled: H5's statistic Δρ(|U|, control
  C6), recomputed on Exploratory analysis E2b's cells, has no defined domain on Δ_fix or on Δ_0."
- *[if `e2.e2b.pooled.dropped_fix` or `e2.e2b.pooled.dropped_0` is not empty, with T-E2-3 to
  T-E2-5]* — append "On Δ_fix, {{list: e2.e2b.pooled.dropped_fix}} is dropped from both sides of
  the comparison, and on Δ_0, {{list: e2.e2b.pooled.dropped_0}}."
- *[if `e2.e2b.pooled.domain_sets_differ` is true, with T-E2-3 to T-E2-5]* — append "Δ_fix and
  Δ_0 therefore pool different domains, so δ_C6 mixes the change of checkpoint with a change of
  domain set, and its reading is not the checkpoint's effect alone."
- Mandatory with each of T-E2-3 to T-E2-6: "These are single-seed, descriptive reads. Among 6
  cells, a Spearman change of 0.10 is about two adjacent swaps; among 9 cells, it is about six.
  W3's mechanism predicts the largest δ_L2 where exploratory analysis E2a flags early e\*. That
  pattern is reported, not tested. H4's and H5's verdicts stand as computed."

**Exploratory analysis E5: is Arm S's compute cap too generous? (`exploratory-plan.md` §6b, as
reconciled at `4cd2b77`, with its dated notes of 2026-12-03.)** The reading rule is §6b's, copied
here so that the sentences are fixed before the data. The `{{e5.…}}` fields come from E5's script,
`docs/paper/exploratory/e5/e5.py` (approved at `d2583f0`), which reads the training logs, with no
GPU. Run E5 once without `--fractions-remeasured`, after the final scorecard. If that run's
`readings.P.d26_flags_cells` is true and the GPU re-measurement is approved and runs, run E5 a
second time with `--fractions-remeasured`. Every `{{e5.…}}` field is then read from the second
run, whose `readings.P` and `readings.E` must equal the first run's, or stop (§0.6). (E5 hashes
each run's `events.jsonl` whole, and checkpoint GC appends to that file, so E5 runs after the
last GC.) It must exist before the fill, and §11 records each run's commit, `inputs` map and
output digest. It writes, in `e5_summary.json`, for each reading (E5-P, the
performance-core share, the realistic one; E5-E, the efficiency-core share, the upper bound) and
each domain, how many Arm S runs, finals and LR-sweep points, would change their stop epoch or
primary checkpoint. **A cell is affected (flagged) under a reading iff that reading moves at least
one Arm S primary checkpoint in it, of a final or of an LR-sweep point** (E5-review ruling I4,
2026-12-03, before any result). A run whose stop epoch moves while its checkpoint does not affects
no cell, but is counted. D26's GPU re-measurement is triggered by the same condition under E5-P
(`readings.P.d26_flags_cells`). For each affected cell in which a final's checkpoint moves, it
writes, as a proxy, Arm S's validation top-1 at the checkpoint it would have selected had it
stopped at the earlier epoch, read from `train_log.csv` (E5-review ruling I2). It writes no Δ: an
affected cell's earlier checkpoint was never kept.
- **Fields.** The fill reads `e5_summary.json`, never E5's stdout, whose per-domain numbers count
  moved checkpoints, not changed runs. Each number is printed by §0.4's rule for the exploratory
  analyses (4 dp, `undefined` for null, counts as integers), and the template is chosen by its
  code field, never from a printed number. Each field is the key named here:
  - the choice between T-E5-1 and T-E5-2: `template_fields["T-E5-1 or T-E5-2"]`, which is
    `readings.P.template`: T-E5-2 iff `readings.P.flags_cells`;
  - `{{e5.p.n_changed}}`, `{{e5.e.n_changed}}`: `template_fields["e5.p.n_changed"]`,
    `["e5.e.n_changed"]`, the runs whose stop epoch or primary checkpoint moves, stop-only runs
    included; a run's stop epoch is its `epochs_trained` (E5-review ruling I1);
  - `{{e5.p.n_stop_only}}`, `{{e5.e.n_stop_only}}`: `template_fields["e5.p.n_stop_only"]`,
    `["e5.e.n_stop_only"]`, the runs whose stop epoch moves while their checkpoint does not;
  - `{{e5.p.n_checkpoint_changed}}`: `readings.P.n_checkpoint_changed` (no `template_fields` key),
    the runs whose primary checkpoint moves, finals and sweep points;
  - `{{list: "domain n"}}`: `template_fields["e5.p.domains"]` in T-E5-2 and `["e5.e.domains"]` in
    T-E5-3, every domain in domain order, zeros included. Each counts `n_changed` per domain, so it
    goes with `{{e5.p.n_changed}}` or `{{e5.e.n_changed}}`;
  - `{{e5.p.not_kept}}`: `readings.P.clauses.not_kept`, the affected cells in which an Arm S
    final's checkpoint moves (e5.py:671 at `d2583f0`);
  - `{{e5.p.sweep_only}}`: `readings.P.clauses.sweep_only`, the affected cells in which no final's
    checkpoint moves and an LR-sweep point's truncation does (e5.py:672). The two lists together
    are the affected cells, `template_fields["e5.p.cells"]` (= `readings.P.affected_cells`);
  - `{{e5.p.sweep_changed}}`: `readings.P.clauses.sweep_changed`, the affected cells where an
    LR-sweep point's truncation moves;
  - `{{e5.val_earlier}}`, `{{e5.val_primary}}`: `template_fields["e5.val_earlier"][c]` and
    `["e5.val_primary"][c]`, for each cell c of `readings.P.clauses.not_kept`. Each is the mean,
    over the cell's Arm S finals with a logged top-1 at both checkpoints, of the validation top-1 at
    the checkpoint Arm S would have selected had it stopped at the earlier epoch, or at the recorded
    primary, in points;
  - `{{e5.delta_earlier}}`: `template_fields["e5.delta_earlier"]`, always null;
  - `{{e5.remeasured}}`: reading G, `template_fields["e5.remeasured"]`, with keys `n_changed`,
    `n_checkpoint_changed`, `n_stop_only`, `affected_cells` and `domains`. It is written
    "{{n_checkpoint_changed}} Arm S primary checkpoint(s) move, in {{list: affected_cells}};
    {{n_changed}} run(s) change their stop epoch or primary checkpoint ({{list: "domain n"}}, from
    its `domains`)". G exists only when E5 is run with `--fractions-remeasured`. That file has W1's
    schema (`slug, backbone, stat, share_of_P_step_pct`, with `median` rows) and a row for every one
    of the 24 Arm S cells, tabular included, or E5 refuses it. It is committed inside the
    repository, under `docs/paper/exploratory/`, before E5 runs;
  - `{{e5.gpu_h}}`: from the ledger, not from E5 (`template_fields["e5.gpu_h"]` is always null).
- **T-E5-1** [E5-P moves no Arm S primary checkpoint: `readings.P.flags_cells` = false]:
  "Exploratory analysis E5 re-applied the frozen Arm S stop rule to the training logs of every Arm S
  run, finals and LR-sweep points, with cap_S reduced by each cell's mask-draw share on a
  performance core (E5-P, the realistic reading). No stop epoch or primary checkpoint changes, so
  the bias that Arm P's mask draw puts into the compute match is bounded and immaterial on this
  grid."
  - *[if `e5.p.n_stop_only` > 0]* — replace "No stop epoch or primary checkpoint changes" with "No
    primary checkpoint changes; {{e5.p.n_stop_only}} Arm S run(s) would stop earlier on the same
    checkpoint".
- **T-E5-2** [E5-P moves some Arm S primary checkpoint: `readings.P.flags_cells` = true]:
  "Exploratory analysis E5 re-applied the frozen Arm S stop rule to the training logs of every Arm S
  run, finals and LR-sweep points, with cap_S reduced by each cell's mask-draw share on a
  performance core (E5-P, the realistic reading). It changes the stop epoch or primary checkpoint of
  {{e5.p.n_changed}} Arm S run(s) ({{list: "domain n"}}), and moves the primary checkpoint of
  {{e5.p.n_checkpoint_changed}} of them. In the affected cells where an Arm S final's checkpoint
  moves, {{list: e5.p.not_kept}}, the primary Δ is biased downward, against Arm P, whatever Δ's
  sign. This is a labelled sensitivity reading: it changes no verdict and does not replace the
  primary Δ."
  - *[if `readings.P.clauses.not_kept` is empty: every affected cell is sweep-only]* — omit the
    sentence "In the affected cells where an Arm S final's checkpoint moves, …, whatever Δ's
    sign."; no direction is stated, and the sweep-only clause below stands alone (E5-review ruling
    I5 of the template review).
  - *[if `readings.P.clauses.sweep_only` is not empty]* — append "In {{list: e5.p.sweep_only}},
    no Arm S final's checkpoint moves; there the bias could act only through the learning-rate
    choice, and its direction is not established."
  - *[if some affected cell's earlier Arm S checkpoint was kept]* (unreachable under the 2026-12-03
    definition; see the dated note in `exploratory-plan.md` §6b) — append "With the earlier Arm S
    checkpoint, Δ is {{list: "cell_id {{e5.delta_earlier}} (primary {{delta}})"}}."
  - *[if some affected cell's earlier Arm S checkpoint was not kept: `readings.P.clauses.not_kept`
    is not empty]* — append "Where the earlier checkpoint was not kept, the proxy is Arm S's
    validation top-1 at the checkpoint it would have selected had it stopped at the earlier epoch,
    read from its training log, with no probe re-run: {{list: "cell_id {{e5.val_earlier}} (at the
    primary checkpoint {{e5.val_primary}})"}}. A proxy is not a Δ."
  - *[if some affected cell has `sweep_changed`: `readings.P.clauses.sweep_changed` is not empty]* —
    append "In {{list: e5.p.sweep_changed}}, the truncation of an LR-sweep point moves earlier. A
    sweep validates only where it stops, so the value the learning-rate selection would have read
    there was never computed, and Exploratory analysis E5 cannot say whether the selected rate
    would change."
  - *[if a GPU re-measurement was approved and ran: `remeasured.given` is true]* — append "The
    mask-draw share was then re-measured on the GPU ({{e5.gpu_h}} GPU-h; {{ledger entry}}):
    {{e5.remeasured}}. It is reported beside E5-P and changes no verdict."
- **T-E5-3** (mandatory, with either; filled from `template_fields`, reading E): "On an efficiency
  core, the stated upper bound (E5-E), {{e5.e.n_changed}} Arm S run(s) would change their stop epoch
  or primary checkpoint ({{list: "domain n"}}). The trainer's threads were observed on performance
  cores during the grid, so E5-P is the realistic reading (`exploratory-plan.md` §6b)."
  - *[if `e5.e.n_stop_only` > 0]* — append "Of the {{e5.e.n_changed}} run(s) under E5-E,
    {{e5.e.n_stop_only}} would stop earlier on the same checkpoint."
- *Why the direction is stated whatever Δ's sign:* a cap that is too generous lets Arm S train
  longer and select a later checkpoint, which can only help Arm S in expectation. That pushes
  Δ = P − S down, whether Δ is positive (Arm P's advantage looks smaller) or negative (its deficit
  looks larger). Saying "toward zero" would be true only for a positive Δ. The argument needs a
  final whose checkpoint moves, so the direction is stated only for those cells: in a sweep-only
  cell the bias could act only through the learning-rate choice (template-review ruling I5,
  2026-12-03, before any result).

**The as-implemented rules (disclosure; Appendix A).** The scorecard's header lists four rules
the code applies that neither the pre-registration nor the frozen readings state
(scorecard.py:717-743; X103). They are part of the computation, so every verdict above was computed under
them; they are disclosed because no frozen text fixes them.
- **T-AI-1** (mandatory): "The analysis code applies four rules that the pre-registration and
  its frozen readings do not state, and the scorecard prints them as a disclosure. (i) In the
  backbone-order test of H3, two backbone effects within 10⁻⁹ of each other are a tie, and a tie
  is a mismatch. (ii) In H3, a complete cell whose pooled seed standard deviation is exactly 0
  is left out of the mean squares and of v̄, and a bootstrap replicate in which a resampled cell
  has a pooled standard deviation of 0 is discarded and counted. (iii) The early-rank slope skips
  a snapshot whose centred RankMe is not finite and is fitted to the remaining points. (iv) The
  realized unstable-mode count at κ = 2 and epoch 2 is computed but not reported."
  (Audit items #29, #33, #56 and N4, in that order. Rule (ii) rests on the controller's ruling of
  Task 14.)

**Context endpoints (never an input to H1–H5).**
- **T-CX-1** (mandatory): "kNN, ranks only: the within-domain Spearman of the kNN-based d with
  the linear d is {{list: "domain: k=10 x, k=20 y, k=200 z"}} (scorecard Context)."
- **T-CX-2** [attentive rows exist]: "The attentive-minus-linear accuracy at Arm P seed 0's
  primary averages {{per domain Δ_att}} points, with probe parameter counts of {{n_params}}.
  Probe capacity is itself a confounder (prereg §10.3)."
- **T-CX-3** [no attentive rows]: "No attentive-probe deltas were measured: ladder item 2
  removed them ({{ledger entry}})."

---

## 9. The decision tree, the abstract sentence and the framing

**The tree in code** (`scorecard.tree_paths`, scorecard.py:617-631; RD-B10). Every row whose
condition holds is reported, in the table's order. Exactly one of rows 3, 4 and 5 always holds,
so "(no row holds)" (scorecard.py:890-891) cannot occur. The framings of
`docs/paper/branch-map-v2.md` are layered on these rows: rows 3–5 pick the headline, rows 1 and 2
are per-domain chain clauses beside it, and row 6 is one of the three H3 framings. Three framings
have no row: B0 (a domain where the chain stayed open), B9 (H3 passed) and B8 (H3 otherwise).

| Row | Condition in code | Framing (`branch-map-v2.md`) | Layer |
|---|---|---|---|
| 1 | some `h4.localizing[d]` = scoping_null **and** anchor OK = yes | B3, "if anchor OK" | chain clause, per domain |
| — | some `h4.localizing[d]` = scoping_null, anchor OK false or not evaluable (the scorecard's note) | B3, "if anchor OK is false or could not be evaluated" | chain clause, per domain |
| 2 | some `h4.localizing[d]` = mechanism_null | B4 (the study-level sentence only if L1 holds in all three domains) | chain clause, per domain |
| 3 | H1 = pass **and** H2 = pass **and** H5 = pass | B1 ("if the chain did not hold in every domain"; or, if it held, "and the held-out confirmation passes" or "fails or does not run", T-HO-1 and T-HO-2) | headline |
| 4 | H1 = pass **and** H2 = pass **and** H5 ≠ pass | B2 (one-epoch parity only if H5 is falsified with control C6 among the falsifiers) | headline |
| 5 | not (H1 = pass and H2 = pass) | B6 (rank only, sign only, or neither) | headline |
| — | H2 = underpowered | B7 (only beside row 5) | sign testability |
| 6 | `h3.interaction_dominated` | B5 | H3 |

**T-TR-1 · row 1.**
> Tree row 1 holds: L1 fails in {{list}}, and the pre-registered anchor qualifier holds. The
> study reports a theory-scoping null for {{list}}.

- **Mandatory:** C-A-c's T-A-2 sentence (ruling C4): the anchor makes an implementation fault
  less likely but does not rule one out.

**T-TR-1n · the scorecard's note** (scorecard.py:904-910): L1 fails, but anchor OK is false or
not evaluable.
> L1 fails in {{list}}, but the pre-registered anchor qualifier is {{not met | not evaluable}},
> so the tree does not read this as a theory-scoping null. The L1 failure is reported as an H4
> result only (05 §8.1).

**T-TR-2 · row 2.**
> Tree row 2 holds: the mechanism-level null holds in {{list}}.

- *[if L1 does not hold in all three domains]* — append "L1 does not hold in {{list: the other
  domains with their L1 state}}, so the mechanism-level null is scoped to {{list}}." (Resolved,
  C2: B4 is a per-domain clause.)

**T-TR-3 · row 3.**
> Tree row 3 holds: H1, H2 and H5 all pass.

- *[if row 1 or row 2 also holds, or L1, L2 or mediation is not `holds` / `uninformative` in some
  domain]* — append "The mediator chain did not hold in every domain ({{list: domain and state}}),
  so the route of the prediction is not established." (Resolved, C1: B1 "if the chain did not
  hold in every domain".) No gauge sentence is written under this clause, and T-HO-1 and T-HO-2
  are not used.
- *[otherwise: the chain held in every domain]* — T-HO-1 or T-HO-2 follows, by the held-out
  confirmation's result.

**The held-out confirmation (B1 with the chain held only; rulings 1 and 3 of
`pre-result-rulings-2026-11-30.md`).** Tree row 3's execution consequence is a pre-registered
two-dataset held-out confirmation, ≤ about 10 GPU-h from the reserve, under a new amendment that
names the datasets from the pre-listed alternates, with filed predictions, before their first GPU
run (05 §8.1 row 3). 05 lists it as optional. The investigator committed it on 2026-11-30, before
any result, for this one outcome: it runs before any gauge is claimed, and if it fails the paper
claims no gauge. The scorecard does not compute it. Its fields are therefore ◇ (§0.3), and its
amendment fixes the pass criterion and the code before the runs. *Why a held-out test before a
gauge:* the 24 grid cells both suggested the reading and tested it. A gauge is a claim about
cells nobody has run yet, and two datasets chosen and predicted in advance are the cheapest test
of that claim the budget allows.

**T-HO-1 · the held-out confirmation passes** [B1, chain held in every domain, and
`{{◇ho.passed}}` = yes by the amendment's criterion].
> A held-out confirmation, pre-registered in {{◇ho.amendment}} before its first GPU run, tested
> |U| on two datasets outside the grid, {{◇ho.datasets}}, chosen from the pre-listed alternates,
> with predictions filed in advance. It passed: {{◇ho.result}}, against the criterion
> {{◇ho.criterion}}. Within the domains, the scale and the training regime tested, |U| can
> therefore serve as a CPU-only reading for choosing a backbone in small-scale transplants, a
> pre-flight gauge. Here the gauge reads a dimension count; that it reads stability beyond
> dimension is not shown.

- **Mandatory:** "It cost {{◇ho.gpu_h}} GPU-h from the reserve. The gauge's value is backbone
  selection at small scale; it is never framed as compute savings at scale."
- The dimension sentence is part of the template and is never dropped (ruling 1).

**T-HO-2 · the held-out confirmation fails or does not run** [B1, chain held in every domain, and
not T-HO-1]. Two states.
- *(a)* [it ran and did not pass]
  > A held-out confirmation, pre-registered in {{◇ho.amendment}} before its first GPU run, tested
  > |U| on two datasets outside the grid, {{◇ho.datasets}}, chosen from the pre-listed alternates,
  > with predictions filed in advance. It did not pass: {{◇ho.result}}, against the criterion
  > {{◇ho.criterion}}. As committed before any result, we therefore claim no gauge. The
  > confirmatory result above stands on the 24 cells that tested it; two held-out datasets test
  > whether the reading carries beyond the grid, not whether it held on the grid.
- *(b)* [it did not run]
  > The held-out confirmation committed for this outcome did not run ({{◇ho.reason}};
  > {{ledger entry}}). As committed before any result, we therefore claim no gauge. The
  > confirmatory result above stands on the 24 cells that tested it.
- *Why "did not run" counts as no pass:* the gauge was conditional on a pass. Skipping this
  confirmation is the fourth and last step of the budget ladder, applied when the projection
  exceeds 240 GPU-h (05 §5.6, item 4), so a skipped run is a foreseeable outcome, and the paper
  words it before knowing whether it happens.

**T-TR-4 · row 4.**
> Tree row 4 holds: H1 and H2 pass, and H5 is {{h5.verdict word}}, decided by
> {{◆deciding_controls}} (the controls the scorecard names under the row).

- *[if H5 is falsified and C6 ∈ `◆deciding_controls`]* — the B2 framing "if one-epoch parity"
  applies (`branch-map-v2.md` B2).
- *[else]* — the B2 framing "otherwise" applies: the value of |U| beyond {{◆deciding_controls}}
  is not established, and no one-epoch wording is used. (Resolved by ruling B3.)
- **The printed label is not copied in either case.** Since `456537e` the scorecard prints row 4
  as `row4_outcome` words it (scorecard.py:642-680): "H1+H2 pass, H5 fails (1-epoch diagnostic
  ties μ; C2 also ties or beats μ)" or "H1+H2 pass, H5 fails (C1 ties or beats μ)" when H5 is
  falsified, and "H1+H2 pass, H5 not supported (no control ties μ; Δρ̂ below the 0.10 margin
  against C6; comparison undefined for C5)" when it is not supported, with the controls of the
  case at hand. The note under the table reads "Under "{{label}}": H5 is {{verdict word}}, decided
  by {{control}} (Δρ̂ {{x}}, one-sided 90% bound {{y}}); …" (scorecard.py:893-903). The filler
  checks that the controls this label and note name equal `◆deciding_controls`, and stops if
  they differ (§0.6). The paper's own sentences (T-H5-1, T-H5-3 and this template) say the same
  thing in words.

**T-TR-5 · row 5.**
> Tree row 5 holds: the confirmatory pair did not both pass (H1 {{h1.verdict word}}, H2
> {{h2.verdict word}}), so the result is reported as mixed (prereg §10.6).

- *[if H1 = pass and H5 ≠ pass]* — append "H5 is {{h5.verdict word}}, decided by
  {{◆deciding_controls}}." (Resolved, C3: the research question's "H1 holds, H5 fails" case is B6
  "if H1 passed and H2 did not"; "one-epoch ties" is said only if control C6 falsified H5.)

**T-TR-6 · row 6.**
> Tree row 6 holds: the grid is interaction-dominated (H3, §5.5).

**The abstract's confirmatory sentence.** The pre-registration requires that both results be
stated pass or fail in the abstract, whatever they are (pr:1933-1934; 04 §7.7), and that a
positive result be claimed only when both pass (pr:1943-1944). The abstract draft's shared
confirmatory sentence (`abstract.md`) is the filled form of these templates.
- **T-AB-1** [H1 = pass and H2 = pass]: "Both confirmatory hypotheses pass: the unstable-mode
  count |U| ranks the benefit within domains (H1), and the unstable fraction f predicts its sign
  (H2)."
- **T-AB-2** [otherwise]: "Of the two confirmatory hypotheses, H1 {{h1.verdict word}} and H2
  {{h2.verdict word}}. By the pre-registration a positive result is claimed only when both pass,
  so the result is reported as mixed."

**Verdict words** (fixed): pass → "passes"; falsified → "is falsified"; not_supported → "is not
supported"; underpowered → "is underpowered"; not_estimable → "is not estimable"; scoping_null →
"returns a theory-scoping null"; mechanism_null → "returns a mechanism-level null".

---

## 10. Template count

| Section | Verdict-state templates | Fixed per-item / descriptive templates |
|---|---|---|
| §5.1 grid | — | 10 (T-G-1 … T-G-10) |
| H1 | 4 (T-H1-0 … T-H1-3) | — |
| H2 | 4 (T-H2-1 … T-H2-4) | 4 domain-status templates (T-H2-s1 … s4) |
| H4 | 4 (T-H4-1 … T-H4-4) | 1 per-domain template (T-H4-d) |
| Anchor | 3 (T-A-1 … T-A-3) | — |
| H3 | 4 (T-H3-1 … T-H3-4) | — |
| H5 | 3 (T-H5-1 … T-H5-3) | 1 per-control template (T-H5-c) |
| Global gate | 3 (T-GG-1 … T-GG-3) | — |
| Secondary, exploratory, context | 11 (T-E1-1 … T-E1-4, T-E2-2 … T-E2-6, T-E5-1, T-E5-2) | 12 (T-FE-1, T-RC-1, T-E2-1, 4 per-domain templates (T-E2-d1 … d4), T-E5-3, T-AI-1, T-CX-1 … 3) |
| Tree | 7 (T-TR-1, 1n, 2 … 6) | — |
| Held-out confirmation | 2 (T-HO-1, T-HO-2) | — |
| Abstract | 2 (T-AB-1, T-AB-2) | — |
| **Total** | **47** | **28** |

In addition there are 30 labelled conditional clauses (C-…; C-H1-i and C-H2-c added in wave 3) and 30 unlabelled ones. *Counting rule:* an unlabelled clause is a list item that begins with `*[if …]*` or `*[otherwise …]*`. The five items whose condition has another form (the global gate's four, on `r_hat`, `flagged` and `discarded_splits`, and §9's `*[else]*`) and the stops are not counted. By this rule there were 22 at `02175a0`; the figures stated earlier (28, then 29 and 32) were never recounted and are withdrawn (fix round 1 of the template review, M4). Task A4 added seven of the 22: T-G-8's undetermined-reading clause, T-H1-3's ruling-A3 case, T-RC-1's undefined-count clause, T-E5-2's three, and T-TR-3's "otherwise". T-G-8 is still counted once, although it now has three states. Task TV added eight: in phase C, Exploratory analysis E2's dropped-domain clause, which goes with T-E2-3 to T-E2-5; in phase E, T-E5-1's stop-only replacement, T-E5-2's sweep clause and T-E5-3's stop-only clause; in fix round 1, T-E2-1's no-e\* clause, Exploratory analysis E2's domain-set clause, and T-E5-2's sweep-only omission and sweep-only clause.

---

## 11. Fill record and deviation log (append-only)

**Fill record** (written once, at the fill):

| Item | Value |
|---|---|
| scorecard commit | `6c99ac8` on `main`. Run once on 2026-12-03, after the fourth push's GitHub receipt (17:00:37Z), exit 0. Its five files are committed in `ad19af7` (gate ledger Entry 22, item 10) |
| `scorecard.md` sha256 | `83d3f94a1ab8e342b202ebefa32139787eb7e7f036c1bc1fbfef25d4356701f0`. Re-hashed at the fill on 2026-12-03, before anything was copied (§0.2 step 2): equal to Entry 22 |
| `grid.csv` / `benefit.csv` / `predictors.csv` sha256 | `9a204dcd70f9785e94c6dd3b801533d1303f80a4c475625ce59d70b66456167c` / `06f57f1d064309e473127c813dd263c176527ca20592a28e8fb37bf1de892737` / `14b3329ddbda9b11a8cc82152ae43729d9df8c261c682f967c8309a55166688a`. Re-hashed at the fill: equal to Entry 22 |
| `diamond_fields.json` sha256 | `089c7944a72d0c7ff7f9c5bcb259c352cba573fc31f099f6b0f1e2ba5a2e8d5b`. Re-hashed at the fill: equal to Entry 22. `deciding_controls.h5` = `falsified`, equal to H5's printed verdict (§0.6) |
| re-verification of §1 against the code (if needed, §0.6) | Not needed. `git diff 02175a0` over the six analysis files is empty at the scorecard commit `6c99ac8` and at the fill's base `6729769` (both re-checked at the fill: 0 bytes). §1 was last re-verified against `02175a0`, before any result (§0.9) |
| the analysis code that ran: `fix/analysis-prereg` merged into `main` (merge commit), and `git diff 02175a0` over the six analysis files empty (§0.6; the original pin was `456537e`, re-pinned in §0.9) | Merge commit `95151f7`, an ancestor of `02175a0` and of `6c99ac8`. The diff is empty at `6c99ac8` (Entry 22, item 8; re-checked at the fill) |
| ledger entries confirming the controller's rulings (A1, A3, A4, B3, C4) and the investigator's approval of `branch-map-v2.md` (C1–C3; `pre-result-rulings-2026-11-30.md`), entered before P7 | Entry 17 (2026-12-01; P7 ran in Entry 22, 2026-12-03). In Call A the user accepted D6 (A3), D7 (A1) and D9 (the A4, B3-label and C4-docstring fixes). Entry 17 also records the Call 1 rulings of 2026-11-30 (`pre-result-rulings-2026-11-30.md`, `22d70de`). Ruling 2 approves branch map v2 (C1–C3), including C4's anchor reading and B3's naming of the deciding controls |
| the framing the tree resolves to: headline (B1, B2 or B6) with its conditionals; B7 if any; chain clauses per domain (B3, B4, B0); H3 framing (B9, B5 or B8) | **Headline:** B6, "if neither" (H1 falsified, H2 underpowered; tree row 5). **B7:** "if scoring only" (19 ≥ 12 sign-resolvable cells, 0 scored domains; all three excluded by the edge rule). **Chain clauses:** B3, "if anchor not OK", in time series, audio and tabular (L1 fails in each and anchor OK is no, so row 1 does not hold; the scorecard's note, T-TR-1n). **H3 framing:** B5 (interaction-dominated; tree row 6). **Abstract:** T-AB-2 |
| E1's script commit (approved at `18fe632`) and output digest, and its reproduction of H5's Δρ̂ and bounds (`exploratory-plan.md` §3) | **Script:** `18fe632`. `e1.py` is the same blob at `ae04205`, where it ran, and at `6729769`; its sha256 equals `e1.json`'s `code["e1.py"]`. **Outputs:** committed in `6729769`. `digest.txt` sha256 `9f07b22894cea70e6fe16d8188e1a2d655f865135f170689c1eb72f84903d9a5` (`sha256sum -c` OK). **Reproduction:** `faithfulness.reproduced` = true, all six controls bit-equal, and the `scorecard.md` check passed. **Reading:** T-E1-2. 2,712 structural replicates − 0 discarded ≥ 1,001 (§0.6) |
| Exploratory analysis E2's script commit (approved at `39e5c92`; any other is a stop, §0.6), its `inputs` map (`e2_summary.json`) and the sha256 of its `digest.txt`, or its exit code if it wrote nothing (`exploratory-plan.md` §4) | **Script:** `39e5c92`. `e2.py` is the same blob at `ae04205`, where it ran, and at `6729769`. **`inputs`:** `benefit.csv` `06f57f1d…` and `predictors.csv` `14b3329d…` (both equal to the scorecard's), `results.csv` `bbdbe6b1…`, `cells.csv` `b7e6e002…`, `predictions-v1.csv` `527a2e59…`, and four manifests (`backbone_recipes`, 3 files; `loader_run_files`, 450; `run_configs`, 192; `train_summaries`, 192). **Digest:** `digest.txt` sha256 `b9f11d8d37dea7516141d0cd2d3888c3fdf4358313dd30878373fa1cbd1350a1` (`sha256sum -c`: 4 of 4 OK). It wrote its outputs, and its faithfulness check passed |
| E5's script commit; for each E5 run (the first, without `--fractions-remeasured`, after the final scorecard; and, if D26's re-measurement ran, the second, with it) its commit, its `inputs` map (`e5_summary.json`) and its output digest (the sha256 of `digest.txt`, which E5 prints); and the reading it reports (E5-P, E5-E; `exploratory-plan.md` §6b) | **Script:** `d2583f0` for both runs (`e5.py` sha256 `b3254839…`, equal to each run's `script_sha256`). **First run** (without `--fractions-remeasured`), recorded for §0.6's comparison: script `d2583f0`, run at `ae04205`, outputs committed in `6729769`. Its `inputs` map is in `e5_summary.json` (1,183 entries). `digest.txt` sha256 `c54a614b92d71b9a49dbb495a8426e1cfce47529b0269fc4c27b1c3dd5559586`. `readings.P.d26_flags_cells` = true. Readings: E5-P `flags_cells` true, 26 of 168 Arm S checkpoints move, 33 stop-only, 16 flagged cells; E5-E `flags_cells` true, 55 of 168 checkpoints move. **Second run** (with `--fractions-remeasured docs/paper/exploratory/d26/out/fractions_remeasured.csv`, from D26 at `29ee682`, script `3d65a41`): run at `29ee682`, outputs committed in `69055a2`. Its `inputs` map has 1,184 entries: the first run's 1,183, every hash unchanged, plus `fractions_remeasured.csv` `46207e14…`. `digest.txt` sha256 `4591fdc0df35157933fc203ff0041df7efafe5dcf11778d07b042aa080f2fb2f` (`sha256sum -c`: 2 of 2 OK). **§0.6:** `readings.P` and `readings.E` are byte-equal to the first run's (`jq -cS`, sha256 P `d0eaedf0…`, E `79e2d856…`; re-checked at the E5 fill). **Reading reported:** T-E5-2, chosen by `template_fields["T-E5-1 or T-E5-2"]`. All the `e5.…` fields come from this run. **Reading G:** 30 of 168 Arm S primary checkpoints move, in 17 cells, and 63 runs change (ts 32, audio 22, tab 9), 33 of them stop-only. D26 charged 0.3040 GPU-h (`d26/out/env.json` `budget.charged_gpu_h` 0.303978299425; gate ledger Entry 23) |
| under B1 with the chain held only: the held-out confirmation's amendment (file, commit, filed before the two datasets' first GPU run), its result, its GPU-hours, and the template used (T-HO-1, T-HO-2 (a) or (b)) | n/a (not B1) |
| the fill | `docs/paper/drafts/results.md`, filled on 2026-12-03 on `paper/results-fill` from `main` `6729769`. The E5 block was a marker line until E5's second run. It was filled on 2026-12-03 from that run, on `paper/results-fill` fast-forwarded to `main` `69055a2` |

**Deviations** (one row per reworded sentence; each also gets a gate-ledger line):

| # | Date | Template ID | Original text | New text | Reason | Ledger entry |
|---|---|---|---|---|---|---|
| — | 2026-12-03 | — | — | — | None at the fill: every sentence in `results.md` is a template sentence, filled and not reworded. Open: T-H5-1's C6 clause (review of the fill, I1) awaits the investigator's ruling; a deviation, if ruled, is added as row 1 | — |
| 1 | 2026-12-06 | T-H5-1, clause "[if C6 ∈ `◆deciding_controls`]" (`results.md` §5.6, H5 verdict paragraph, sentences 2–3) | "The one-epoch diagnostic (control C6) ranks benefit as well as \|U\| or better (Δρ̂ = 0.1866, one-sided 90% lower bound -0.0909): \|U\| is not shown to beat it. By the pre-registration, this one-epoch parity removes the 'before any training' headline, and the paper leads with the mediator chain and theory scoping (prereg §5 H5)." | "Against the one-epoch diagnostic (control C6), \|U\| is ahead at the point estimate but is not shown to beat it (Δρ̂ = 0.1866, one-sided 90% lower bound -0.0909). The pre-registration reads "any control ties or beats μ" as "μ is not shown to beat it" (prereg §5 H5), so it scores this as one-epoch parity, and by the pre-registration that parity removes the 'before any training' headline. The pre-registration's further consequence of one-epoch parity, that collapse diagnostics rather than the a-priori theory carry the predictive power (prereg §5 H5), is not drawn here: control C6's own pooled correlation with benefit is near zero (\|ρ_pooled\| = 0.2089 − 0.1866 = 0.0223). The mediator-chain lead that the pre-registration attaches to this parity belongs to the pre-declared framing in which H1 and H2 both pass; this paper's framing is the decision tree's, below." (amended 2026-12-06, see the reason) | Two statements were false for this outcome (review of the fill, I1). (1) "As well as \|U\| or better": Δρ̂ = +0.1866 puts \|U\| ahead at the point estimate; only the bound is ≤ 0. The clause's "Why" note assumed "Δρ̂'s sign says which" and did not foresee Δρ̂ > 0 with a bound ≤ 0. (2) "The paper leads with the mediator chain": `branch-map-v2.md` (approved 2026-11-30) attaches that reframe to B2 (tree row 4), while the tree resolved to B6, and the §5 tree sentence says the tree "does not read this as a theory-scoping null". Kept: the verdict, both numbers, "not shown to beat it", and the pre-registered removal of the 'before any training' headline. Ruled by the controller under the investigator's delegation ("continue autonomously", 2026-12-06), reversible by the investigator. **Amended on 2026-12-06, in the M7 fix round** (whole-paper review B, B-I4; the controller's ruling, item 10): the first version's clause "; the data do not show control C6 ranking benefit as well as \|U\|" is deleted, because it added a comparison in \|U\|'s favour that nothing tested (H5's one-sided test asks only whether \|U\| beats control C6). In its place a sentence states that the pre-registration's third consequence of one-epoch parity (pr:1112–1114) is not drawn, and why. Its number is exact arithmetic on two printed values: on the full data H5's Δρ̂ is ρ_pooled(\|U\|) − \|ρ_pooled(C6)\| with the same per-domain Spearman, weights and `stats.pooled` as H1's ρ_pooled (`robustness.py` `h5` and `_paired`; `confirm.py` `h1` and `rho_dom`), and no domain is dropped for control C6 (scorecard H5 table, "Dropped: none"), so \|ρ_pooled(C6)\| = 0.2089 − 0.1866 = 0.0223 (unrounded 0.208929 − 0.186607 = 0.022321, `docs/paper/latex/figures/f3_rank_summary.csv` and `f7_controls.csv`). The "new text" column shows the amended text | Entry 24 |
| 2 | 2026-12-06 | none: an added sentence (`results.md` §5.1, after the sign-resolvability sentence) | — | "All 19 sign-resolvable cells have Δ̂ < 0: in each, the Arm P runs' mean test top-1 is below the Arm S runs'. Over all 24 cells, Δ̂ < 0 in 23; the exception, `forda__b3` (Δ̂ = 1.4411), is not sign-resolvable (Figure F2)." | The template has no sentence stating the sign of the pre-registered outcome measure Δ. §5.3's edge-rule sentences say each domain's resolvable cells "all have the same true sign" without naming it, so the text never said that JEPA pretraining lost (found at M7 by the Discussion and front-matter tasks). The sentence only counts signs of the printed Δ̂ and the `resolvable` flag in `results/benefit.csv` (sha256 `06f57f1d…`); it adds no statistic and no interpretation. Ruled by the controller under the investigator's delegation ("continue autonomously", 2026-12-06), reversible by the investigator | Entry 24 |
| 3 | 2026-12-06 | T-A-3, its implementation clause "With T-A-1 or T-A-3" (`results.md` §5.4.1, last sentence) | "… rests on the oracle comparison and the clean-room re-implementations alone (Appendix D)." | "… rests on the oracle comparison and the clean-room re-implementations alone (Appendix A.9.2)." | A wrong pointer: Appendix D is the compute appendix; the re-implementation checks are Methods §4.7.2, which the build typesets as Appendix A.9.2 (found at M7 by the appendix task). Only the pointer changes. Ruled by the controller under the investigator's delegation ("continue autonomously", 2026-12-06), reversible by the investigator | Entry 24 |
| 4 | 2026-12-06 | the mandatory clause with T-E2-3 to T-E2-6 (`results.md` Appendix C, E2b pooled) | "W3's mechanism predicts the largest δ_L2 where exploratory analysis E2a flags early e\*." | "r2 W3's mechanism predicts the largest δ_L2 where exploratory analysis E2a flags early e\*." | A key fix: the key "W3" has no entry in Appendix A.8, and "r2 W*n*" is the key A.8 maps to the referee review r2. No meaning changes. The change was made at M7 by the appendix task (`0fea24f`) and was not logged then; it is logged here in the M7 fix round (whole-paper review A, A-I3). Ruled by the controller under the investigator's delegation ("continue autonomously", 2026-12-06), reversible by the investigator | Entry 24 |

---

## Why a pre-committed results template

*A note for the investigator, not for the paper.*

- **The thresholds were frozen; the sentences were not, until now.** The pre-registration
  fixes *what counts* as a pass. It does not fix *how a result is described*. That second gap
  is where researcher degrees of freedom usually return. A not-supported H1 can be written up as
  "trending positive", and an underpowered H2 as "promising in two domains". Each wording is
  defensible alone, and each is chosen after the data are seen. Fixing the sentence now, while
  every outcome is still possible, closes that gap in the same way the freeze closed the
  threshold gap.
- **Why each sentence follows the code's decision order.** The scorecard checks the states in a
  fixed order, and the first that applies wins. H2 shows why that matters. Two scored domains can
  each have a balanced accuracy of 0.83 and a CI that reaches down to 0.5. Checked in the order
  pass, then falsified, that is a pass. Checked in the pre-registered order, falsified, then
  pass (which the code follows), it is a falsification. Listing the templates in the code's order
  makes the filler's choice the code's choice, with nothing left to judge.
- **Why "copy the printed string" and not "round to 2 decimals".** Next to a threshold,
  rounding is a decision. If ρ = 0.49996 is shown as 0.50, a reader sees a pass on a value that
  failed. The scorecard has already decided each comparison with the frozen tie rule (RD-B9). The
  text should show the same digits that decision used.
- **Why the caveats are mandatory and attached to verdicts.** A caveat that is optional gets
  dropped from the good-news branches and kept in the bad-news ones. Each caveat here was written
  down before the data: H1's power at ρ ≈ 0.6, the count's saturation and its dimension ordering,
  control C4's constant audio values, and the decoupling residuals. So each travels with every
  outcome it qualifies, whichever way the result goes.
- **Why some places say UNRESOLVED instead of picking a side.** Writing the template forced
  every pre-registered branch to meet the code that decides it, and in a few places they do not
  meet. The clearest is H5. The tree's "honest demotion" branch is written for "the one-epoch
  diagnostic ties μ", but the code fires it when μ fails against *any* control. If μ loses only to
  dataset size, the pre-registered framing would say something false. Settling that now, before
  the grid finishes, is a decision made blind. Settling it after P7 would be one more fork in the
  garden. In wave 3 (2026-11-30, still blind) the controller ruled on B3 and C4, and
  `branch-map-v2.md` derived framings from the code that settle C1–C3. Only A1, a missing
  computation rather than a wording choice, was left open, and the code at `456537e` computes it
  under both readings of "the cap", so nothing is open now. The code was changed to match the
  sentences, not the sentences to match an outcome: no result existed when either was written.
- **Why rewording is allowed but logged.** A template can be wrong in ways nobody foresaw, for
  example a sentence that is ungrammatical for an edge case. Forbidding every change would push
  such fixes underground. Logging them keeps them visible: a reader can check each change against
  the original and judge whether it moved the claim.
