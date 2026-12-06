# The paper's LaTeX pipeline

The paper is written in markdown, one draft per section, in `docs/paper/drafts/`. This folder
turns those drafts into an arXiv-ready PDF draft. Nothing here edits a draft: the markdown stays
the single source of the text, and everything generated goes to `build/`, which git ignores.

## Building

```sh
cd docs/paper/latex
make                      # every outcome branch, each alternative in a labelled box
make BRANCH=B3            # the text of one outcome branch only
make BRANCH=B1,B5         # co-occurring branches (see "Branch selection" below)
make md                   # only the markdown -> LaTeX step
make clean                # delete build/
```

The PDF is `build/main.pdf`. The conversion report is `build/build-report.txt`, and you should
read it after every build (see "Reading the build report" below).

You need pandoc (3.x), pdflatex, bibtex and latexmk. `build.py` uses only the Python standard
library. The Makefile still runs it through the project environment
(`uv run --frozen --offline --no-sync python -I -B`, with `CUDA_VISIBLE_DEVICES=` empty and
`nice`), as the project rules ask for every Python call.

## How it works, and why it is split this way

```mermaid
flowchart LR
    accTitle: The two steps of the paper build
    accDescr: build.py reads the markdown drafts, the bibliography, the caption drafts in the figure snippets' headers and the index of diagram renders, and writes one LaTeX file per draft into build, using pandoc for the markdown itself, plus a file of figure captions. latexmk then compiles main.tex, which inputs those files and the diagram PDFs, runs bibtex, and writes build/main.pdf. The diagram PDFs are drawn beforehand, from the same drafts, by render_diagrams.py.
    D["docs/paper/drafts/*.md"] --> B["build.py<br/>project conventions<br/>+ pandoc"]
    R["docs/paper/references.bib<br/>(else research bib)"] --> B
    F["figures/*.tex<br/>(caption drafts in<br/>their headers)"] --> B
    D -.->|"when a diagram changes"| RD["render_diagrams.py<br/>+ mermaid-cli"]
    RD -.-> G["diagrams/*.pdf<br/>diagrams/index.json"]
    G --> B
    B --> T["build/*.tex<br/>build/references.bib<br/>build/unicode.tex<br/>build/figcaptions.tex"]
    M["main.tex<br/>preamble, title, figures"] --> L["latexmk<br/>pdflatex + bibtex"]
    T --> L
    G --> L
    L --> P["build/main.pdf"]
```

**Step 1, `build.py`.** pandoc already knows markdown: emphasis, lists, pipe tables, `$…$` maths,
footnotes. What it cannot know is this project's own conventions, so `build.py` handles those
before and after pandoc runs:

| Convention in the drafts | What `build.py` does | Why |
|---|---|---|
| Front matter: the `# Draft — …` title and the status, sources and provenance notes | Drops everything before the first `##` heading | These notes are for the investigator. They describe the draft, they are not the paper. |
| Closing notes: `## Why this framing (note for the reader; not paper text)`, `## Why it's written this way`, `## Placeholder index`, `## Positioning summary …` | Drops a `##` section whose title starts with "Why", "Placeholder index" or "Positioning summary", any section titled "…not paper text" or "note for the reader", and any section that opens with *"A note for the … not … the paper"* | Same reason. The rule is in `NOT_PAPER_*` at the top of `build.py`. |
| `---` between sections | Dropped | In LaTeX a thematic break prints a stray rule. |
| Hand-written heading numbers (`### 4.2.1 …`, `## D.0 …`, `## Appendix C: …`) | Strips them and lets LaTeX number the headings, then **checks** that LaTeX's number equals the draft's, warning on each mismatch. A `.0` start (`7.0`, `D.0`) sets the counter so LaTeX also counts from 0. | The prose cross-refers by number ("§4.2.3", "Appendix D.1.4"). If LaTeX numbered differently, every such reference would silently point to the wrong place. |
| A draft whose `##` headings are subsections (threats §7, appendices A and D) | Emits the `\section{…}` itself, titled from the table at the top of `build.py` | Those drafts put the section's name in their H1 title, which is front matter. |
| Appendix material inside a body draft: Methods `### 4.7 … (appendix material)` and `### 4.8 … (appendix material)`; the results' `## Appendix C: …` part | Splits `results.md` at `## Appendix C` (`RESULTS_APPENDIX`): the part before it is §5 (`build/results-template.tex`, a name kept from when §5 was the boxed template), and the part from it on is Appendix C (`build/results-appendix.tex`, which `main.tex` inputs after Appendix B, `build/appendix-benefit.tex`). Splits `methods.md` at `### 4.7` (`METHODS_APPENDIX` in `build.py`). §3–§4.6 stay in the body (`build/methods.tex`); §4.7–§4.8 become `build/methods-appendix.tex`, which `main.tex` inputs right after Appendix A, so they are typeset as its last subsections, A.9 and A.10. The new numbers are computed from the number of `## A.n` subsections in `appendix-preregistration.md`. Every prose reference to a moved subsection, in any draft, is renumbered in the build: "Methods §4.7.6" prints "Appendix A.9.6", and "§4.7.3" prints "§A.9.3". The "(appendix material)" tag is dropped from the moved headings. The report lists the mapping and the count of references renumbered | The draft keeps Methods in one file, so its cross-references stay checkable while the text is edited, but in the paper a reader wants §4 to end with the design. Provenance, deviations and the anchor tables are evidence for the appendix that documents the pre-registration. The markdown is never edited: the split happens only in `build/`. |
| Mermaid diagrams | The diagram's vector PDF from `diagrams/`, centred under its title (its `accTitle`), at its natural size or shrunk to fit the text block, and unnumbered. A `### Figure F1: Title` heading right above a diagram makes it a numbered figure instead: a float labelled `fig:F1`, captioned by the paragraph right below the diagram that opens with `*Figure F1.*`. A render is used only if `diagrams/index.json` lists the sha256 of that exact block; otherwise the diagram prints as a grey placeholder box quoting its description (`accDescr`), and the report warns with its draft line | pdflatex cannot run mermaid, so the diagrams are drawn beforehand (see "Diagrams" below). The hash check means a diagram edited after it was drawn can never print its old drawing without a warning. |
| ``[arXiv:ID, `key`]``, `[arXiv:ID]`, `[arXiv:ID†]`, `;`-lists, and ``[arXiv:ID, `key`, Appendix B.3]`` | `\citep{key}`; a bare ID is looked up by `eprint` in the bibliography; a locator becomes `\citep[Appendix B.3]{key}`. An ID with no bib entry prints as a red `[arXiv:ID]` and is listed in the report. | Citing by arXiv ID keeps the drafts checkable against the arXiv API; the paper needs BibTeX keys. |
| `[[TBD: …]]`, `{{field}}`, `[TBD-…]` (also inside backticks) | A red `\tbd{…}` | A missing number must be impossible to miss in the PDF. |
| `<!-- USER DECISION: … -->`, `<!-- LEDGER NOTE: … -->` | A small orange note | pandoc would drop HTML comments silently, and these are open decisions. |
| `**Table N. Title.** text` right above a pipe table | Becomes the table's caption, numbered by LaTeX, and the build **checks** that LaTeX's number equals the draft's N, warning on each mismatch. A table without such a paragraph gets no caption and takes no number (`\uncaptionedtable` in `main.tex`: longtable would otherwise step the counter for it too) | Otherwise it is a bold paragraph and the table has no number. The prose cites tables by the draft's number ("Table 4"), so the printed number must be that one: before this rule, the uncaptioned tables pushed methods' Tables 5 and 6 to 15 and 16. |
| Pipe tables written `\|---\|---\|` | Column widths set from the content (each column at least its longest word), tables set one size smaller, two for six columns or more | pandoc sizes wide tables by the number of dashes, so equal dashes give a two-letter ID column as much room as a sentence. |
| Greek letters and maths symbols typed as Unicode (μ, ρ̂, ≥, ×) | `build/unicode.tex` declares each one that appears | pdflatex only knows Latin characters by default; arXiv compiles with pdflatex. |

**Step 2, `latexmk`.** `main.tex` holds the preamble (article class, natbib, hyperref, booktabs,
amsmath, pgfplots with `compat=1.18`, xcolor, a DRAFT watermark), the title and author, and an
`\input` of each built section. The title is T1, "Does a Stability Ratio Predict When JEPA
Pretraining Helps? A Pre-Registered Test of Drive-vs-Decay Beyond Its Home Regime", under every
outcome: the investigator fixed it before any result (`docs/paper/pre-result-rulings-2026-11-30.md`,
ruling 1; outline §1), so the build no longer offers the other options. latexmk reruns pdflatex and bibtex until the citations and
cross-references settle. That is why it is used instead of a fixed number of pdflatex runs.

## Branch selection

The drafts were written before the verdicts of H1–H5 were known, so they carried alternatives,
one per outcome branch of `docs/paper/branch-map-v2.md` (B0–B9). At M7 (2026-12-06) they are
assembled for the outcome that happened, the framing B6, B7, B3 and B5 (results template §11):
the markers and the untaken alternatives are removed, so `--branch all` and
`--branch B6,B7,B3,B5` typeset the same text. The pre-result drafts, markers included, stay in
git history at `6c99ac8`, and the build still reads them. The drafts mark the alternatives in
HTML comments:

| Marker | Meaning | Where it is used |
|---|---|---|
| `<!-- B1 -->`, `<!-- B3–B7 -->`, `<!-- B1, B5 -->` | an alternative for those branches (any of them) | all drafts |
| `<!-- B1 only: … -->` | an alternative only B1 keeps | introduction, item 6 |
| `<!-- B3 --> sentence…` inside a paragraph | a sub-sentence of a group | introduction, B3–B7 |
| `- <!-- B4 --> item` | a list item for one branch | discussion §6.5 |
| `<!-- B1, if H3 passed -->` | a conditional: depends on an outcome the branch does not fix | discussion, abstract |
| `<!-- B5 splice sentence (…) -->`, `<!-- B2 + U1 splice sentence -->` | a sentence that joins another branch's block (`+` means both) | abstract |
| `<!-- UNCOVERED: U1 — … -->` | a verdict combination no pre-registered branch covers | abstract, discussion, conclusion |

An alternative's extent is the blockquote right below its marker (introduction, abstract), or,
when there is none, the paragraphs up to the next comment line, heading or `---` (discussion,
conclusion). A conditional inside a branch block is one paragraph.

- **`--branch all`** (the default) typesets every alternative, each in a box labelled with its
  branch: blue for B-branches, amber for the uncovered U-combinations. Sub-sentences get a small
  inline tag. This is the view for reviewing the paper as a whole.
- **`--branch B3`** keeps the text of B3 and drops the other alternatives, so you can read the
  paper as it would read under that outcome. Conditional alternatives stay in their labelled
  box, because the branch alone does not decide them. Splice sentences and U-blocks are dropped.
- **`--branch B1,B5`** previews co-occurring branches. A splice sentence is kept when all its
  branches are selected, and it then replaces the standalone block of the branch it splices in.
  This follows the markers literally, so it is only as good as the markers: see the limits below.

§5 is typeset from `results.md`, the results template filled from the final scorecard (its
sentences were selected by verdict strings, not by branch, so it never carried branch markers).
The template itself, `results-template.md`, is not typeset; it is the pre-result record.

## Figures

F1 is the introduction's mermaid diagram, typeset by `build.py` as a float with its caption
paragraph (see "Diagrams" below). F2, F2b and F3–F8 are placed by `\figstub` in `main.tex`: each
checks for its snippet `figures/<snippet>.tex` and `\input`s it, and only when the snippet is
missing does it print a framed box naming the figure, its planned content (`outline.md` §5) and
the section it serves. F2b, the Arm R floor, is a figure of its own placed right after F2: §5.1
cites both.

**Numbering.** The text cites figures by the plan's ids, "Figure F2", "Figure F2b", so the
captions print the same ids rather than a running number. Inside each figure float,
`\jepafigid{F2b}` (defined in `main.tex`) sets `\thefigure` to the id, which is then what the
caption, `\ref{fig:F2b}` and a list of figures print. The float's group keeps the change local,
and LaTeX's figure counter still steps, so hyperref's link targets stay distinct.

The figure pipeline (`tools/figures.py`, `docs/paper/figures.md`) writes, per figure, tidy CSVs
plus a pgfplots snippet such as `f3_rank_transport.tex`. `main.tex` loads `pgfplots` with the
`groupplots` library and `compat=1.18`, and defines `\jepafigdir` as `figures`. The snippets in
`figures/` are the real ones: `tools/figures.py --in results --out docs/paper/latex/figures
--root .` wrote them from the final scorecard's exports (records commit `fe5ab44`, gate ledger
Entry 23), and with `--root` it refuses unless the exports regenerate byte for byte. One caution:
the snippets are sized for a full-width `figure*` in a two-column layout and have not been checked
at this single-column width.

**Captions.** Each snippet's comment header carries a caption draft, written by the figure
pipeline from the `CAPTION_*` constants in `src/jepa_mu/analysis/figures.py` and hedged to hold
under every outcome branch. `build.py` copies each draft, verbatim, into
`build/figcaptions.tex` as a macro `\jepacap@<snippet>`, and `\figstub` prints it as the
figure's caption (its short title argument only feeds the list of figures). The caption is read
from the snippet rather than copied into `main.tex` so that it cannot drift from the figure: a
regenerated snippet brings its caption with it. The thresholds a caption states are formatted from
the frozen constants, and `tests/analysis/test_analysis_figures.py`
(`test_captions_format_the_frozen_thresholds`, `test_f4_caption_states_h2_checks_in_the_codes_order`)
checks them in the `CAPTION_*` constants. That test does not read the snippets, so a snippet
left behind after a caption change would still print its old caption; regenerating the figures
is what keeps the two equal. A snippet without a usable draft keeps a red `\tbd` caption, and
the build report warns.

## Diagrams

The drafts draw their diagrams in mermaid, as text, so they stay reviewable in a diff. pdflatex
cannot run mermaid, so `render_diagrams.py` draws each one beforehand into a vector PDF,
`diagrams/<draft>-<k>.pdf` (the k-th diagram of that draft), and writes `diagrams/index.json`.
The index gives, for each PDF, the sha256 of the diagram's source (the lines between its fences,
joined by newlines, exactly as `build.py` sees them), its draft and line at render time, and the
label-wrapping width it was drawn with; it also records the mermaid-cli, mermaid and browser
versions and the mermaid configuration. Only the PDFs and the index are committed.

`build.py` typesets a PDF only if the index lists the hash of the block it replaces. Edit a
diagram and forget to re-render it, and the build prints the placeholder box and a warning
naming the draft and line, never the stale drawing. **After editing a diagram, re-render.**

The renderer is `@mermaid-js/mermaid-cli` **12.2.0** (mermaid 12.4.1), driven by the system
Chromium. It is installed outside the repository, from the public npm registry, with the
browser download skipped; nothing else is fetched (the CLI serves its own fonts and scripts
locally to the browser):

```sh
D=/path/outside/the/repo          # e.g. a scratch folder
mkdir -p "$D" && cd "$D"
echo '{"name": "diagram-render", "private": true}' > package.json
PUPPETEER_SKIP_DOWNLOAD=1 npm install --save-exact @mermaid-js/mermaid-cli@12.2.0
echo '{"executablePath": "/usr/bin/chromium", "args": ["--no-sandbox", "--disable-gpu"]}' \
  > puppeteer.json

cd <repository root>
PATH=~/.nvm/versions/node/v25.9.0/bin:$PATH CUDA_VISIBLE_DEVICES= \
  uv run --frozen --offline --no-sync python -I -B docs/paper/latex/render_diagrams.py \
  --mmdc "$D/node_modules/.bin/mmdc" --puppeteer-config "$D/puppeteer.json"
```

How the drawings are made, and why:

- **The same blocks as the build.** The script imports `build.py` and uses its draft table and
  text filters, so it draws exactly the diagrams the paper typesets (none from a dropped reader
  note, for instance).
- **Neutral and embeddable.** Mermaid's greyscale `neutral` theme with the `classic` look (no
  drop shadows); a diagram's own `classDef` colours still apply, as in Figure F1. Labels are set
  in DejaVu Sans, which has every symbol the diagrams use (μ, Σ₁₁, ⊙, ᵀ, ≈, →), and the script
  stops if `pdffonts` finds a font that is not embedded.
- **As legible as the page allows.** `main.tex`'s `\jepadiagramgraphic` prints a drawing at its
  natural size, where mermaid's labels are 12 pt, and shrinks it only to fit the text width and
  0.9 of the text height. A wide diagram therefore loses text size. To keep as much as possible,
  the script draws each diagram at three label-wrapping widths (120, 200 and 400 px) and keeps the
  one that will print largest: narrow wrapping shortens a left-to-right chain, wide wrapping a
  top-down one. It prints, per diagram, the size its labels will have. Below about 6 pt a label
  is hard to read at 100 %; the fix then is in the diagram's source (its direction or its split
  into rows), which is the draft's text.
- **Not byte-reproducible.** Chromium stamps each PDF with its creation time, so a re-render
  changes the PDFs even when nothing else did. The hashes in the index are of the sources, which
  is what the build checks.

## Reading the build report

`build/build-report.txt` lists, for each draft, what was dropped as non-paper text, how many
alternatives, citations and placeholders were found, and every warning. Three kinds matter:

- **unmapped arXiv IDs**: cited, but with no entry in the bibliography. They print red.
- **heading-number mismatches**: the draft's prose refers to a number LaTeX will not print.
- **draft constructs fixed in the build** (a `$…$` with a space before the closing `$`, a line
  starting `[...]:` that markdown would swallow as a link definition). The build works around
  them, but the draft should be fixed, because other markdown tools will mangle them too.

## What is not handled yet

- **The arXiv abstract field** is plain text, with no citations or LaTeX. The abstract here
  cites Drive-vs-Decay with `\citep`; the submission form needs it as "(arXiv:2610.02344)".
- **Branch selection on the pre-result drafts** (`6c99ac8`) has two known limits, which the M7
  assembly made moot for the current drafts. The introduction's B5 and B7 sentences sit inside
  the B3–B7 group, after a preamble that is wrong beside B1, so `--branch B1,B5` prints that
  preamble. Editorial instructions inside paper text ("Keep the sentence of each branch below
  that applies … and delete the rest") are not applied; they print, or are lost, as written.
- **Code blocks** print verbatim (wrapped). Placeholders inside them stay literal.
- **Layout** is the plain one-column article class. A venue style, `figure*` placement and
  final float tuning belong to M7.
