# Paper figures: data, snippets, and how to regenerate them

This page is the how-to and the why for the paper's figures. The figure *plan* (what each
figure must show, and for which hypothesis) is `docs/paper/outline.md` §5, with the experiment →
section → figure map in §3.3. The code is `src/jepa_mu/analysis/figures.py` (one function per
figure, plus a writer) and the thin entrypoint `tools/figures.py`. The tests are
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
  T["tools/figures.py --in results --out DIR [--root .]"]
  V["scorecard.Verdicts<br/>(re-evaluated with --root)"]
  OUT["DIR/*.csv + DIR/*.tex<br/>DIR/figures-preview.tex"]
  TEX["paper .tex<br/>\input{DIR/f3_rank_transport.tex}"]
  R --> SC --> EX --> T
  R -. "--root" .-> V --> T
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
  F6, F7, and the anchor CIs in F8. The exports do not carry these statistics. They exist only in
  the `scorecard.Verdicts` object that `scorecard.evaluate` returns. With `--root`, the tool
  re-evaluates them from the same inputs the scorecard read. It first regenerates the three
  exports into a temporary folder and refuses to continue unless they are byte-identical to the
  ones in `--in`. That check guarantees the marks and the verdicts come from **one** grid, never
  from a stale export next to fresh verdicts.

**Assembly only.** `figures.py` computes no statistic, compares nothing against a threshold and
recomputes no CI. Each number is taken from the module that owns it. There is one exception. F2's
floor panel needs the Arm P and Arm S mean accuracies, which the exports don't carry. The code
computes them with `stats.arm_mean`, the same function the benefit module uses, and refuses the
exports unless P − S equals the exported Δ to within 1e-9.

## 3. Regenerating the figures

Run these from the repository root, once the final scorecard has written its exports (P7):

```bash
# 1. the final scorecard writes results/scorecard.md and the three exports
uv run --frozen python -I -m jepa_mu.analysis.scorecard

# 2. the figures, with every verdict layer (re-runs the scorecard's bootstraps: CPU only)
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
| Exit 1 with the reason | A missing or refused input (bad header, a ragged row, a Δ mismatch, exports that `--root` does not regenerate, an empty smoke log). |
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
| Triangle | A cell with a degenerate-flagged Arm P run | It stays in every statistic, so it stays in every figure, marked. A collapsed representation is exactly what low μ predicts (04 §7). |
| Hollow circle (cross in F4) | An incomplete cell (a run failed and could not be completed) | The rank statistics drop it. The reader should see what was dropped. |
| Filled vs hollow (F4) | Sign-resolvable vs not | Shape, not colour, so it survives greyscale. |
| Heavy outline (F2) | A sign-resolvable cell | The same distinction, in a heatmap. |
| "CI unbounded" label | A bootstrap CI with an infinite bound | pgfplots silently drops the infinite side of an error bar. A short one-sided bar would look *more* precise than the truth, so the CI is labelled instead. |

A gate-3-dropped slot (`in_grid = false`, not an anchor) appears in no figure. The anchors appear
only as context (F5, F8).

## 6. The figures

The CSV columns are in the file headers. This section covers what each figure shows, why it has
that form, and where it differs from the outline. Each snippet's header carries a **caption
draft**. Every draft is hedged: it states what the marks are and what the pre-registered reading
would be, and it holds under every outcome branch of outline §4 (B1–B7). Under a null branch,
the same figure is the evidence.

### F1: design schematic (not generated)

F1 is a hand-drawn schematic with no data (outline §5). It belongs in the paper source, not here.

### F2: the benefit grid (`f2_benefit_grid`, `f2b_arm_floor`)

- **Shows:** every grid cell as one heatmap tile: rows are datasets grouped by domain (a gap
  between domains), columns are backbones b1–b3. Each tile shows the colour for d, the printed
  d and its 95 % CI, a heavy outline if it is sign-resolvable, † if flagged, and an empty tile
  labelled "incomplete".
- **Why a heatmap with printed values:** the grid *is* the artifact. A reader should see all
  cells at once and be able to read any value exactly. Colour gives the pattern; the text gives
  the number.
- **F2b (the Arm R floor)** is a separate dot plot instead of the outline's inset. Per cell, it
  shows the Arm P mean and the Arm S mean in points on one accuracy axis, with the Arm R floor
  as a tick. Comparing levels needs a common axis; an inset per domain would crowd the heatmap
  and give each domain its own scale. The floor is context only and enters no test.

### F3: H1, within-domain rank transport (`f3_rank_transport`)

- **Shows:** one scatter per domain, with the filed μ count on x and d with its 95 % CI on y.
  When verdicts are given, a right panel shows each domain's Spearman ρ and the pooled ρ with its
  CI, against the dashed 0.5 bar.
- **Why a horizontal forest for the ρ panel:** it gives one row per domain, the labels read
  horizontally, and each printed value has its own row. A vertical layout needed rotated labels
  that collided.
- **Differs from the outline:** the outline asks for a "within-domain Spearman + CI per
  panel". H1 files **no per-domain CI**: `H1Result` carries only the pooled CI. The per-domain
  whisker is therefore the **leave-one-dataset-out range** (`h1_leverage`, report-only), and
  the caption says so. Adding a per-domain CI would need a new statistic in the scorecard, not a
  figure change.

### F4: H2, sign prediction (`f4_sign_prediction`)

- **Shows:** per domain, cells ordered by their filed `frac_unstable`, with Δ and its hybrid
  95 % interval (the interval that decides resolvability). A dashed line marks the frozen θ\*, and
  each side is labelled "pred. −" / "pred. +". The note under each panel gives the balanced
  accuracy with its CI, or the pre-registered reason the domain is not scored.
- **Why the boundary comes from the filed classes:** the line sits between the last
  predicted-negative and the first predicted-positive cell. Those classes are read **as filed**
  from `prereg/predictions-v1.csv`, never recomputed. If the filed classes are not a clean
  threshold on that ordering, the code refuses the input rather than drawing a misleading line.
  The printed θ\* value comes from `frozen.THETA_STAR`.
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

### F6: H3, variance decomposition (`f6_variance`; verdicts only)

- **Shows:** left, the variance shares (main effects, backbone, dataset, interaction) with
  bootstrap CIs, against the dashed 60 % bar. Right, per domain, the fitted backbone main effects
  α̂_b with the backbones in descending T_b order. A strictly falling line is an exact rank
  match; the panel title says match / mismatch / undefined.
- **Why dots with CIs instead of stacked bars:** stacked bars can't carry a CI per component,
  and the reader can't compare the middle segments. One dot per share on a common 0–1 axis can.
- **Differs from the outline:** the outline asks for "one bar per domain + pooled". H3's shares
  are computed **on the full grid only** (`H3Result.shares`). There is no per-domain
  decomposition to plot. As with F3, that would be a new statistic.

### F7: H5, controls (`f7_controls`; verdicts only)

- **Shows:** a forest plot, one row per control C1–C6, with the paired-bootstrap Δρ and a whisker
  to its one-sided 90 % lower bound. A solid line marks 0 and a dashed line marks the 0.10 margin.
  A domain dropped for a constant control is noted at right.
- **Why a forest plot:** it is the standard form for "several estimates against one reference",
  and it reads at a glance which controls clear the margin.

### F8: smoke pair and anchors (`f8_anchor_smoke`)

- **Shows:** left, the centred-RankMe trajectories of the `-mulo`/`-muhi` smoke pair, labelled
  directly at the line ends (needs `--root`, which reads `runs/`). Right, the anchor cells'
  early-rank slope with the 95 % CI where anchor OK was evaluated (needs verdicts).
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
non-resolvable cell, a CI with an infinite bound, and a domain whose ρ is undefined. It also
includes a complete made-up `scorecard.Verdicts` (checked to be the real type) and a smoke log
with a duplicated step.

What the tests pin:

- **Transforms:** row order, ties and their tie-break, columns, CIs carried through exactly,
  flagged and incomplete cells kept and marked, the dropped slot excluded, and anchors only as
  context.
- **Refusals:** a wrong header, a ragged row, P − S ≠ Δ, μ differing between exports, filed H2
  classes that are not a threshold, a missing filed row, text a pgfplots CSV cannot hold, and a
  foreign file in `--out`.
- **Snippets:** each `.tex` plots exactly its own CSVs (F4's two inlined tables are named in a
  comment instead), every column it names exists, every zero line comes with 0 in range, and
  every snippet carries a caption draft.
- **Determinism:** two runs produce byte-identical files, preview included.
- **The tool:** exit codes 0/1/2, and the `--root` path, including the refusal of stale exports.

What the tests do **not** cover: how the figures look. That was checked by compiling
`figures-preview.tex` on the synthetic data and looking at every page, but only on 15 synthetic
cells. The real grid has up to 24, so the F2 height and the F4 tick labels should be looked at
again on the first real run.

## 8. Notes for whoever edits the snippets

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
- `clip=false` is set so labels can sit outside the axis. Anything drawn at a data coordinate
  outside the range is then drawn too, which is why the zero rows exist.
