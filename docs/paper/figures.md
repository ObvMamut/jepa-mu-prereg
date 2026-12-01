# Paper figures: data, snippets, and how to regenerate them

This page is the how-to and the why for the paper's figures. The figure *plan* (what each
figure must show, and for which hypothesis) is `docs/paper/outline.md` §5, with the experiment →
section → figure map in §3.3. The code is `src/jepa_mu/analysis/figures.py` (one function per
figure, the `--root` integrity check `verdict_layers`, and a writer) and the thin entrypoint
`tools/figures.py`, which only parses arguments and prints refusals. The tests are
`tests/analysis/test_analysis_figures.py`, on the synthetic exports in
`tests/fixtures/figure_exports.py`.

**Status.** The pipeline is built and tested **on synthetic data only**. No real result has been
read or plotted. The real figures come from the final scorecard's exports, which exist only
after the grid is complete (P7). Until then, nothing here says anything about the outcome.

---

## 1. Why the figures are CSV files plus pgfplots snippets

The obvious way to draw a figure in Python is matplotlib. We can't use it here, and the reason
is worth understanding.

- **The environment is frozen while the grid runs.** The preflight fingerprints `uv.lock` and
  the installed package set. Adding a plotting library in the middle of the grid would change the
  environment that the running grid was checked against. The rule is: no new dependency, and never
  touch `pyproject.toml` or `uv.lock`.
- **So Python draws nothing. LaTeX draws.** For each figure, the code writes two kinds of file:
  1. one or more **tidy CSVs** holding exactly the values the figure plots (one row per mark,
     one column per variable);
  2. one **pgfplots snippet** (`.tex`) that reads those CSVs and draws the figure when the
     paper compiles.

Three properties make this better than a PNG, not just a workaround:

| Property | Why it matters for this paper |
|---|---|
| **The CSV is the audit trail** | A reviewer, or you in six months, can check any dot against a row. The figure can't show a number that isn't in a file. |
| **Vector output in the paper's own fonts** | pgfplots draws with the paper's fonts at any zoom level. Nothing is rasterised or rescaled. |
| **Re-plottable with any tool** | If the environment ever gains a plotting library, the same CSVs feed it unchanged. |

An SVG preview was optional in the brief and was not built. Instead, every run writes
`figures-preview.tex`, a standalone document with one page per figure. Compiling it checks that
every snippet compiles and lets you look at the result.

## 2. Data flow

```mermaid
flowchart LR
  subgraph inputs["Inputs (read only)"]
    R["results/results.csv<br/>results/cells.csv<br/>configs/, runs/"]
    P["prereg/predictions-v1.csv<br/>(filed H2 classes, sha256-checked)"]
    S["runs/&lt;smoke pair&gt;/mediators.jsonl"]
  end
  SC["python -I -m jepa_mu.analysis.scorecard<br/>(final scorecard, P7)"]
  EX["results/grid.csv<br/>results/benefit.csv<br/>results/predictors.csv"]
  MD["results/scorecard.md<br/>(the committed report)"]
  B["bytes of the three exports<br/>(read once)"]
  T["tools/figures.py --in results --out DIR [--root .]"]
  VL["figures.verdict_layers<br/>regenerate exports, compare to the bytes;<br/>render verdicts, compare to scorecard.md"]
  OUT["DIR/*.csv + DIR/*.tex<br/>DIR/figures-preview.tex"]
  TEX["paper .tex<br/>\input{DIR/f3_rank_transport.tex}"]
  R --> SC --> EX --> B --> T
  SC --> MD
  R -. "--root" .-> VL
  B -. "--root" .-> VL
  MD -. "--root" .-> VL
  VL -. "Verdicts" .-> T
  P --> T
  S -. "--root" .-> T
  T --> OUT --> TEX
```

There are two layers, and the split exists for a reason.

- **The marks** (every dot, cell and bar that stands for a grid cell) come from the scorecard's
  three **exports**. They are read with their headers checked against the package's own column
  constants (`benefit.GRID_COLUMNS`, `scorecard.BENEFIT_CSV_COLUMNS`,
  `scorecard.PREDICTOR_COLUMNS`), so a renamed or reordered column is refused instead of being
  silently mis-plotted.
- **The verdict layers** are F3's ρ panel, F4's balanced-accuracy notes, F5's per-link strip,
  F6, F7, and the anchor CIs and notes in F8. The exports do not carry these statistics. They
  exist only in the `scorecard.Verdicts` object that `scorecard.evaluate` returns. With
  `--root`, `figures.verdict_layers` re-evaluates them from the same inputs the scorecard read,
  and binds them twice before any figure uses them:
  1. **To the marks.** It regenerates the three exports into a temporary folder and refuses
     unless each is byte-identical to the bytes the marks were parsed from. The tool reads `--in`
     exactly **once**; those same bytes are parsed, hashed into each snippet's header, and
     compared here. (A second read of the folder would leave a window: a scorecard rewriting
     `results/` between the two reads could put fresh verdicts beside stale marks, and the check
     would pass.)
  2. **To the paper's report.** It renders those verdicts with `scorecard.render` and refuses
     unless the result equals the committed `results/scorecard.md` byte for byte (the final
     render records no time, so this is exact). Without this, the figures would show a
     *re-derivation*: if the analysis code changed after the scorecard was committed, a figure
     could disagree with the numbers in the paper's tables and nothing would say so.

  Together these guarantee that the marks, the verdict layers and the reported scorecard come from
  **one** grid and **one** version of the code, to the precision `scorecard.md` prints (4 decimals).
  F8's smoke-trajectory panel is the exception. It is read from `runs/<smoke>/mediators.jsonl`, the
  immutable P1 smoke runs, and is bound to no committed record. It is context, not a verdict layer.

**Assembly only.** `figures.py` computes no statistic, reclassifies nothing and recomputes no CI. Its one
threshold comparison is the θ\* guard (M5): it refuses when the filed H2 classes disagree with
`frac_unstable >= THETA_STAR`, and never re-labels a cell. Each number is taken from the module that owns it. There is one exception. F2's
floor panel needs the Arm P and Arm S mean accuracies, which the exports don't carry. The code
computes them with `stats.arm_mean`, the same function the benefit module uses, and refuses the
exports unless P − S equals the exported Δ to within 1e-9.

**The smoke logs are a hard dependency of `--root` (recorded, not changed).** `--root` also
reads the smoke pair's `mediators.jsonl` for F8's left panel, and a missing or empty log refuses
the whole `--root` run, so F3's ρ panel, F4's notes, F5's strip, F6 and F7 would be lost over a
context-only panel. The review suggested decoupling them; the ruling for now is to keep the
dependency and document it. The smoke pair are P1 runs (`runner.p1.SMOKE_RUN_IDS`), so their
logs are in `runs/` long before the final scorecard, and in practice they exist. If one is ever lost, the marks-only run (step 2' below)
still works, and the decoupling is a small change to `tools/figures.py`.

## 3. Regenerating the figures

Run these from the repository root, once the final scorecard has written its exports (P7):

```bash
# 1. the final scorecard writes results/scorecard.md and the three exports
uv run --frozen python -I -m jepa_mu.analysis.scorecard

# 2. the figures, with every verdict layer (re-runs the scorecard's bootstraps: CPU only;
#    refuses unless the exports and results/scorecard.md are exactly what step 1 wrote)
CUDA_VISIBLE_DEVICES= uv run --frozen python -I tools/figures.py --in results --out <DIR> --root .

# 2'. marks only (no verdict layers: F6 and F7 are left out, the other figures lose their
#     verdict panels/notes); fast, reads only the exports and the filed predictions
CUDA_VISIBLE_DEVICES= uv run --frozen python -I tools/figures.py --in results --out <DIR>

# 3. look at them: one page per figure (build files go elsewhere, see below)
cd <DIR> && pdflatex -interaction=nonstopmode -output-directory=<BUILD> figures-preview.tex
```

The tool's rules, and the reason for each:

| Rule | Why |
|---|---|
| `--out` must not be `--in` | The exports are inputs; the figures folder is output. Mixing them is how an export gets overwritten. |
| `--out` must be empty, or hold only files this run writes | A figure left from an earlier run on other data (say F6 from a `--root` run) would otherwise sit beside fresh ones and look current. This is also why the preview's `.aux/.log/.pdf` go to `-output-directory`: a stale PDF next to new CSVs is exactly the confusion the rule prevents. |
| Exit 1 with the reason | A missing or refused input: an export with a bad header, a ragged row or no data row, a Δ mismatch, filed H2 classes that disagree with the frozen θ\*, exports that `--root` does not regenerate, a `results/scorecard.md` that is missing or is not the render of these verdicts, a missing or empty smoke log. |
| Exit 2 | A usage error. |
| Byte-identical output for the same inputs | Rows follow `DOMAIN_ORDER` and the cells.csv position, floats are written with `repr`, and no timestamp is recorded. A regenerated figure diffs clean unless the data changed. Each snippet's header names the sha256-12 of the exports it was built from. |

`pdflatex` prints "the current plot has no coordinates" warnings. These are expected: each mark
style is its own filtered `\addplot`, and a panel with, say, no flagged cell has nothing to draw
for the flagged style.

## 4. Including a figure in the paper

The preamble needs:

```latex
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\newcommand{\jepafigdir}{figures}   % the folder holding the CSVs, relative to the main .tex
```

Then, per figure:

```latex
\begin{figure*}[t]
  \centering
  \input{figures/f3_rank_transport.tex}
  \caption{...}   % start from the caption draft in the snippet's header
  \label{fig:h1}
\end{figure*}
```

How the pieces connect:

- Every snippet reads its CSVs as `\jepafigdir/<name>.csv`, and `\providecommand` defaults
  `\jepafigdir` to `.`. Setting the macro once in the preamble points every figure at the folder.
- Every snippet carries its own colours and styles (`\definecolor`, `\tikzset`, `\pgfplotsset`
  for the `jf…` keys), so it compiles alone and every figure shares one visual system.
- Widths are fractions of `\linewidth`, tuned for a full-text-width figure (`figure*` in a
  two-column layout). They have **not** been checked at single-column width.
- **arXiv compiles your source.** The `figures/` folder, CSVs included, must be in the
  submission. If compile time becomes a problem, pgfplots' `external` library can cache each
  figure as a PDF. That is a paper-build decision; it changes nothing here.

## 5. The visual system

Each rule below exists so that a reader can decode every figure in the same way, including in
greyscale or with a colour-vision deficiency. The categorical and diverging colours were checked
with the `dataviz` skill's palette validator, not chosen by eye. The status colours are that
skill's reserved status palette, and they always come with a word.

| Encoding | Meaning | Why |
|---|---|---|
| Blue `#257DE0` | The one data series (grid cells) | Categorical slot 1. One series needs no legend colour game. |
| Orange `#F47230` | A second series: Arm S in F2b, the anchors (context) | Slot 2 passes the all-pairs colour-vision check against slot 1. |
| Red `#EC4647` · grey `#EFEFEF` · blue `#338CED` | Diverging scale for d in F2 (d < 0, 0, d > 0) | Polarity is the question, so we use two hues and a **neutral grey midpoint**, symmetric about 0. The printed sign carries polarity in greyscale. |
| Green / amber / red with a word | F5 strip: holds / indeterminate / fails | Status colours are reserved for status. They always come with the status **word**, never colour alone. Any other reading is a hollow grey ring with its word. |
| Solid thin grey line | Zero | Zero is a reference, not data, so it stays recessive. Every panel with a zero line also includes 0 in its y range, so the line is never off the axis and the reader always sees where 0 is. |
| Dashed line | A pre-registered threshold (H1's ρ ≥ 0.5, H2's θ\*, H3's 60 %, H5's 0.10 margin) | Dashed means "a bar we committed to before seeing data". |
| Triangle (F3, F5); † (F2, F2b, F4) | A cell with a degenerate-flagged Arm P run | It stays in every statistic, so it stays in every figure that draws it, marked. A collapsed representation is exactly what low μ predicts (04 §7). A test requires every table with a `flagged` column to have a plot that selects `flagged==1`. |
| Hollow circle (cross in F4) | An incomplete cell (a run failed and could not be completed) | The rank statistics drop it. The reader should see what was dropped. |
| Filled vs hollow (F4) | Sign-resolvable vs not | Shape, not colour, so it survives greyscale. |
| Heavy outline (F2) | A sign-resolvable cell | The same distinction, in a heatmap. |
| "CI unbounded" label | A finite d whose bootstrap CI has an infinite bound | pgfplots silently drops the infinite side of an error bar. A short one-sided bar would look *more* precise than the truth, so the CI is labelled instead. |
| "d = ±∞ (G10)" at the panel edge (F3, F5); neutral labelled tile (F2) | A complete cell whose two arms are each constant: s_pooled = 0, so d = ±∞ | It ranks at its extreme, so it **is** in every ρ. pgfplots discards an infinite coordinate, so drawn naively the cell would vanish from the figure while still moving the statistic. It is drawn at `d_edge`, 15 % of the panel's finite span beyond its finite extent, and labelled; F2 gives it a grey tile, since no colour on a bounded scale means ∞. |
| Log x-axis with round ticks (F3, F5) | The filed μ count, when every μ is positive | See F3 below. |

A gate-3-dropped slot (`in_grid = false`, not an anchor) appears in no figure. The anchors appear
only as context (F5, F8).

## 6. The figures

The CSV columns are in the file headers. This section covers what each figure shows, why it has
that form, and where it differs from the outline. Each snippet's header carries a **caption
draft**. Every draft is hedged: it states what the marks are and what the pre-registered reading
would be, and it holds under every outcome branch of outline §4 (B1–B7). Under a null branch,
the same figure is the evidence. Every pre-registered threshold a caption states is formatted
from `frozen` (or from the module that owns it: `confirm.MIN_DOMAINS`,
`secondary.H3_MIN_ORDER_DOMAINS`, `robustness.H5_BOUND_PCTL`), never retyped, so an amendment
cannot leave a caption behind. F6's "chance 1/6" is computed as 1/3! from the backbone count. A
test checks each caption for its formatted constants as whole clauses, so a dropped clause fails
it too. That test reads the same constants as the captions, so it cannot catch a wrong value;
catching one is the job of the verdict tests. Design facts such as "epochs 0--5" are typed in
the caption.

### F1: design schematic (not generated)

F1 is a hand-drawn schematic with no data (outline §5). It belongs in the paper source, not here.

### F2: the benefit grid (`f2_benefit_grid`, `f2b_arm_floor`)

- **Shows:** every grid cell as one heatmap tile: rows are datasets grouped by domain (a gap
  between domains), columns are backbones b1–b3. Each tile shows the colour for d, the printed
  d and its 95 % CI, a heavy outline if it is sign-resolvable, † if flagged, and an empty tile
  labelled "incomplete". A cell with d = ±∞ (G10) gets a neutral grey tile labelled
  "d = +∞ / −∞, G10" instead of a colour.
- **One layout rule:** F2 and F2b place rows with the same function (`_grouped_rows`: one row
  per dataset or cell, half a row of gap between consecutive non-empty domains), and F2 reads its
  tick labels and domain spans from the table it plots, so labels and tiles cannot drift apart.
  Dataset names are escaped for every TeX special before they are typeset.
- **Why a heatmap with printed values:** the grid *is* the artifact. A reader should see all
  cells at once and be able to read any value exactly. Colour gives the pattern; the text gives
  the number.
- **F2b (the Arm R floor)** is a separate dot plot instead of the outline's inset. Per cell, it
  shows the Arm P mean and the Arm S mean in points on one accuracy axis, with the Arm R floor
  as a tick, and a † beside the Arm P dot of a flagged cell. Comparing levels needs a common
  axis; an inset per domain would crowd the heatmap and give each domain its own scale. The floor
  is context only and enters no test.

### F3: H1, within-domain rank transport (`f3_rank_transport`)

- **Shows:** one scatter per domain, with the filed μ count on x and d with its 95 % CI on y.
  When verdicts are given, a right panel shows each domain's Spearman ρ and the pooled ρ with its
  CI, against the dashed 0.5 bar.
- **Why a horizontal forest for the ρ panel:** it gives one row per domain, the labels read
  horizontally, and each printed value has its own row. A vertical layout needed rotated labels
  that collided.
- **Why a log μ axis (review M16):** H1 reads only ranks, so the axis must show the rank order
  faithfully, and it should also let the reader see the filed values. Filed μ spans about two
  decades across datasets (≈1.8k to ≈262k), and within a dataset b3 is about twice b1. On a linear
  axis every panel bunches by dataset: the cells of the small-μ datasets pile up at the left
  edge, so their order, the very thing H1 tests, is unreadable. A log axis is monotone, so
  left-to-right is still exactly the rank order Spearman uses, and the spacing becomes readable.
  The alternative, a rank axis, was rejected: it throws away the filed values, and an incomplete
  cell (drawn hollow, out of the ranks) has no rank to be placed at. The log axis is used only
  when every μ in the figure is positive, since a μ of 0 has no logarithm and would be dropped
  silently; otherwise the axis is linear. Ticks are round values chosen per panel (decades if two
  fit, else 1-3 steps, else 1-2-5 steps bracketing the data), because pgfplots alone labels a
  narrow log panel with fractional decades such as "159".
- **Infinite d:** a cell with d = ±∞ (G10) is drawn at the panel edge with a "d = ±∞ (G10)"
  label, as a dot or a triangle as its flag says (see §5). It stays visible as long as it stays
  in ρ.
- **Differs from the outline:**
  - The outline asks for a "within-domain Spearman + CI per panel". H1 files **no per-domain
    CI**: `H1Result` carries only the pooled CI. The per-domain whisker is therefore the
    **leave-one-dataset-out range** (`h1_leverage`, report-only), and the caption says so.
    Adding a per-domain CI would need a new statistic in the scorecard, not a figure change.
  - The outline's "summary band" is drawn as one dot with its CI per row (each domain's ρ, then
    the pooled ρ). A band suggests a continuum; these are a few separate estimates, and a dot
    with a whisker is the standard form for that.

### F4: H2, sign prediction (`f4_sign_prediction`)

- **Shows:** per domain, cells ordered by their filed `frac_unstable`, with Δ and its hybrid
  95 % interval (the interval that decides resolvability). A dashed line marks the frozen θ\*, and
  each side is labelled "pred. −" / "pred. +". † marks a flagged cell. The note under each panel
  always gives **k of n resolvable** (the outline's "unresolvable cells greyed, counted"; drawn
  with or without verdicts), then, with verdicts, the balanced accuracy with its CI, or the
  pre-registered reason the domain is not scored: excluded as one-sided, excluded by the edge
  rule (no resolvable cell, or all of one true sign), under `H2_MIN_SCORED` resolvable, or no
  grid cell at all.
- **Why the boundary comes from the filed classes:** the line sits between the last
  predicted-negative and the first predicted-positive cell. Those classes are read **as filed**
  from `prereg/predictions-v1.csv`, never recomputed. If the filed classes are not a clean
  threshold on that ordering, the code refuses the input rather than drawing a misleading line.
  The printed θ\* value comes from `frozen.THETA_STAR`, so a second guard makes sure the two
  describe one threshold: every filed `theta_star_domain` must equal `frozen.THETA_STAR`, and
  every filed class must equal `frac_unstable >= θ*_dom` (07 D13's rule). A disagreement is
  refused, never reclassified. The real `prereg/predictions-v1.csv` passes this check (all
  primary and alternate rows were checked).
- **The caption's decision sentence follows the code:** H2's checks are applied in the order of
  `confirm._h2_verdict` (underpowered, then falsified, then pass, else not supported; the first
  that applies is reported). The caption is assembled from `figures.H2_RULES`, and a test derives
  the order from `_h2_verdict` itself, on inputs that satisfy two outcomes at once, and pins
  `H2_RULES` to it.
- **Inlined tables:** the threshold position and the notes are only a few numbers, so they are
  typed into the snippet. Their CSVs (`f4_sign_threshold.csv`, `f4_sign_summary.csv`) are still
  written and are named in a `% values inlined from` comment. A test pins that the typed-in
  values equal the CSV rows.

### F5: H4, the mediator chain (`f5_mediator_chain`)

- **Shows:** top row, L1: μ against the early-rank slope per domain, with the CIFAR-100 anchors
  as a fourth, context-only panel. Bottom row, L2: early-rank slope against d. Each panel title
  gives that link's ρ and 95 % CI. Below the panels, a strip gives each link's pre-registered
  reading per domain: L1, L2, mediation, and the localizing call.
- **Why a strip of words:** under a null branch the strip *is* the localization result (outline
  §5). Words with status colours read in greyscale and in a sentence.
- The μ axes (top row and the anchors panel) are logarithmic under the same rule as F3, and an
  infinite d in the L2 row is drawn at the panel edge, labelled, as in F3.

### F6: H3, variance decomposition (`f6_variance`; verdicts only)

- **Shows:** left, the variance shares (main effects, backbone, dataset, interaction) with
  bootstrap CIs, against the dashed 60 % bar. Right, per domain, the fitted backbone main effects
  α̂_b with the backbones in descending T_b order. A strictly falling line is an exact rank
  match; the panel title says match / mismatch / undefined.
- **Why dots with CIs instead of stacked bars:** stacked bars can't carry a CI per component,
  and the reader can't compare the middle segments. One dot per share on a common 0–1 axis can.
- **Differs from the outline:**
  - The outline asks for "one bar per domain + pooled". H3's shares are computed **on the full
    grid only** (`H3Result.shares`). There is no per-domain decomposition to plot. As with F3,
    that would be a new statistic.
  - The outline lists a "seed error" share. H3's shares are shares of **non-seed** variance, so
    seed error is not one of them (it is what the per-cell means average over). The figure plots
    the statistic H3 tests; adding seed error would change the denominator and the meaning of
    the 60 % bar.
- The caption names both falsifiers: an interaction share above the combined main effects, and
  a mismatch in at least two domains when H1 passes (RD-B6).

### F7: H5, controls (`f7_controls`; verdicts only)

- **Shows:** a forest plot, one row per control C1–C6, with the paired-bootstrap Δρ and a whisker
  to its one-sided 90 % lower bound. A solid line marks 0 and a dashed line marks the 0.10 margin.
  A domain dropped for a constant control is noted at right, and so is a defined Δρ̂ whose bound
  is undefined (every replicate discarded): without the note, a dot with no whisker would read
  as a very tight bound.
- **Why a forest plot:** it is the standard form for "several estimates against one reference",
  and it reads at a glance which controls clear the margin.

### F8: smoke pair and anchors (`f8_anchor_smoke`)

- **Shows:** left, the centred-RankMe trajectories of the `-mulo`/`-muhi` smoke pair, labelled
  directly at the line ends (needs `--root`, which reads `runs/`). Right, the anchor cells'
  early-rank slope with the 95 % CI where anchor OK was evaluated (needs verdicts).
- An anchor with no early-rank slope (ladder item 1 dropped its runs) has no mark. It is left
  out of the panel rather than shown as an empty tick, and named in a note under the figure,
  followed by the scorecard's `anchor_notes` (which anchors anchor OK read, and why it is not
  evaluated when it is not), escaped for TeX.
- **The caption states the limits:** this is a sanity check, not a reproduction of the
  theory's boundary. Code validity rests on the oracle comparison and the audits (App. D).
- If a run logged a step twice, the **first logged** value is plotted, so a re-logged step
  can't silently replace the original.

### A-figs (not generated)

The appendix robustness figures (plateau vs fixed-horizon, linear vs kNN, disattenuated vs raw,
retrieval audit, wall-clock) are not built yet. They read the same exports and would follow the
same pattern.

## 7. How it is tested

The tests never touch a real result. They do not read `results/results.csv`,
`results/interim/` or `runs/`. The fixture builds fake exports **from the column constants
themselves**. It has 15 cells over five datasets and three backbones, plus two anchors and one
gate-3-dropped slot, and it includes every special case: a flagged cell, an incomplete cell, a
non-resolvable cell, a CI with an infinite bound, a cell with d = +∞ (constant arms), and a
domain whose ρ is undefined. Its filed H2 classes follow 07 D13's rule with the frozen θ\*. It also
includes a complete made-up `scorecard.Verdicts` (checked to be the real type) and a smoke log
with a duplicated step.

What the tests pin:

- **Transforms:** row order, ties and their tie-break, columns, CIs carried through exactly,
  flagged and incomplete cells kept and marked, the dropped slot excluded, and anchors only as
  context.
- **Refusals:** a wrong header, a ragged row, an export with no data row, P − S ≠ Δ, μ differing
  between exports, filed H2 classes that are not a threshold or disagree with the frozen θ\*, a
  missing filed row, text a pgfplots CSV cannot hold, and a foreign file in `--out`.
- **Snippets:** each `.tex` plots exactly its own CSVs (F4's two inlined tables are named in a
  comment instead), every column it names exists, every zero line comes with 0 in range, and
  every snippet carries a caption draft. Beyond that, a small parser in the tests reads each
  `\addplot`'s style, filter conditions and x/y columns, and F3, F4 and F5 are pinned plot by
  plot. A swapped axis, an inverted flag, or a filled mark on unresolvable cells fails a test.
- **Infinite d:** an infinite d stays in every table, marked, with an edge position beyond the
  panel's finite values, and is drawn and labelled; F2's colour plot never sees it.
- **Captions:** each contains its frozen constants, and F4's decision order matches the order
  derived from `confirm._h2_verdict`.
- **Determinism:** two runs produce byte-identical files, preview included.
- **The tool and `verdict_layers`:** exit codes 0/1/2; the `--root` path; the refusal of each
  stale export (in `verdict_layers` and through the tool); the refusal of a `scorecard.md` that is
  not the render; and a race test in which the exports change on disk after the tool has read
  them, which must still be refused. The stale-export tests were checked against a mutant with
  the byte comparison removed (7 tests fail), and the race test against the earlier tool that
  re-read the folder (it fails).

What the tests do **not** cover: how the figures look. That was checked by compiling
`figures-preview.tex` on the synthetic data and looking at every page, but only on 15 synthetic
cells. The real grid has up to 24, so the F2 height, the F4 tick labels and the log-axis ticks
should be looked at again on the first real run.

## 8. Notes for whoever edits the snippets

**Why `figures.py` is one file (about 2,000 lines).** The review noted a clean seam between the
tables and the TeX side and offered an optional split. The ruling is to keep one file: each
figure's table function and its snippet are read and changed together (a new column means a new
filter in the snippet), and keeping them side by side makes that pairing easy to review. The file
is organised one section per figure, tables first, then snippets.

These are pgfplots behaviours that cost time to find:

- `nodes near coords` on a `scatter` plot replaces the mapped fill colour. Put text labels in
  their own `\addplot` with `mark=none`.
- A NaN point meta maps to the *lowest* colour. Filter such rows out; don't leave them in.
- Select rows with `y filter/.expression={(\thisrow{col}==1) ? y : nan}`; pgfplots discards
  the NaN rows (`unbounded coords=discard`).
- Styles used in a bare `\node`/`\draw` must be defined with `\tikzset`, not `\pgfplotsset`.
- The pgfplots CSV reader has no quoting, so a text cell can't hold a comma. The writer refuses
  one. Non-finite values are spelled `nan` / `inf`.
- `\to` inside a tick-label list breaks the parser. Use `\rightarrow`.
- pgfplots discards an infinite coordinate (`unbounded coords=discard`), so a d = ±∞ point would
  vanish. Draw it at a finite edge position (`d_edge`) and label it.
- On a log axis narrower than a decade, pgfplots labels fractional decades ("159", "263"). Give
  `xtick` explicitly (`_log_ticks`).
- `clip=false` is set so labels can sit outside the axis. Anything drawn at a data coordinate
  outside the range is then drawn too, which is why the zero rows exist.
