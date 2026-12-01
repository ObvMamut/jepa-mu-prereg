# L-report: the paper's LaTeX pipeline

**Status: DONE_WITH_CONCERNS.** The PDF builds from all ten drafts with `make`, with exit 0, no
undefined citations or references, no LaTeX or package warnings and no BibTeX warnings. The
concerns are three draft constructs that pandoc mangles. The build works around them, but they
should be fixed in the drafts. They are listed per draft below.

Worktree: `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts`, branch
`paper/drafts-r2`. Nothing was committed, and no draft was edited.

## Files produced (all under `docs/paper/latex/`)

| File | What it is |
|---|---|
| `build.py` | Converts the drafts to `build/*.tex`. Stdlib only, plus pandoc 3.6. Options: `--branch all\|B1…B7\|B1,B5` and `--title T1…T5`. |
| `main.tex` | The driver: article class, natbib (authoryear), hyperref, booktabs, amsmath, pgfplots `compat=1.18` with `groupplots`, xcolor, a DRAFT watermark (draftwatermark), title options T1–T5 (T1 is the default), `\author{\tbd{TBD}}`, an `\input` per built section, the bibliography from `build/references.bib`, and figure stubs F2–F8. Appendices B and C are red stubs, so the reproducibility appendix keeps the letter D. |
| `Makefile` | `make` runs build.py through uv (niced, with `CUDA_VISIBLE_DEVICES=` empty) and then latexmk. The PDF goes to `build/main.pdf`. Also `BRANCH=`, `TITLE=`, `make md` and `make clean`. |
| `README.md` | How to build, what each project convention becomes and why, how branch selection works, how the figure snippets plug in, and what is not handled yet. |
| `.gitignore` | `/build/` |

Generated files, all gitignored: `build/<draft>.tex`, `build/md/<draft>.md` (the markdown pandoc
actually saw, for debugging), `build/references.bib`, `build/unicode.tex` (45
`\DeclareUnicodeCharacter` lines), `build/buildinfo.tex`, `build/build-report.txt` and
`build/main.pdf`.

## Page count

- **110 pages** in the default view (`--branch all`, every alternative boxed, title T1), with
  all 10 of 10 drafts present.
- For comparison, `--branch B3` gives 97 pages, `--branch B1,B5` 98, and `--branch B1 --title T2`
  also compiles. Each was checked, and the final build was left in the `all` view.

## Warnings

LaTeX and BibTeX, from the final `make`:

- undefined citations: **0**. Undefined references: **0**. Multiply defined labels: **0**.
- LaTeX/package warnings: **0**. An earlier build had one hyperref "Suppressing link with empty
  target", caused by the results template's `[if …]:` lines (see that draft below). It is gone.
- BibTeX warnings: **0**.
- **Overfull hboxes: 5**, all in `methods`:
  - Eq. (2), a display, 3.3 pt too wide;
  - Table 1 (9 columns, already in `\footnotesize`): the header "Domain" is 7.5 pt over, twice
    (once on the first page and once in the repeated head), "ElectricDevices" 1.4 pt and the
    "SpeechCommands v0.02" row 15.7 pt.
- Underfull hboxes: 11 (badness only, mostly narrow table cells).

build.py's own warnings, 3, also in `build/build-report.txt`:

1. `[methods]` an inline math span with a space before its closing `$`, fixed in the build.
2. `[results-template]` the heading "5.1 Anchor OK" is numbered 5.1 in the draft, but LaTeX
   numbers it 5.4.1.
3. `[results-template]` 7 lines start with `[...]:`, which markdown reads as link reference
   definitions. They are escaped in the build.

## Unmapped citations

- **0 unmapped** against `docs/paper/references.bib`, which has 106 entries. The papers cite 91
  distinct keys, and every key is in that bib. No draft key was replaced by an eprint lookup:
  the "remapped" list is empty.
- For the record, if `references.bib` were missing, the fallback (`research/literature/bibliography.bib`)
  would leave **48** IDs unmapped:
  1707.05589 1709.06560 1711.10337 1805.08974 1811.08883 1902.03545 1905.12784 2002.12462
  2004.10964 2006.04647 2006.06882 2006.07733 2011.10566 2011.13377 2101.08134 2102.06810
  2102.11005 2103.06944 2104.08878 2105.04906 2110.09348 2205.06226 2207.07048 2210.00638
  2303.01986 2311.18807 2312.04000 2402.11337 2404.08471 2407.03475 2409.06612 2410.19560
  2506.09985 2602.02603 2603.16281 2603.22649 2605.27734 2606.06539 2609.32928 2609.35473
  2610.13237 2610.27364 2611.04338 2611.05577 2611.18868 2611.18914 2611.21596 2611.35007.
  The fallback copy also escapes the raw `_` in the research bib's `Torch.manual_seed` title,
  which would otherwise break the reference list.
- No new arXiv ID or DOI is cited anywhere in this work. Nothing was fetched.

## Layout check (pdftoppm, 70 dpi; the PNGs are in the scratchpad)

The PNGs are in `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/L/`:
`page-1-001.png`, `page-7-007.png` and `page-50-050.png`. Earlier builds were also looked at
for pages 20 (methods Table 1), 37 (results template) and 45 (figure stubs).

- **Page 1:** the T1 title, a red [TBD] author, the build line (10 of 10 drafts, branch view),
  the faint diagonal DRAFT watermark, and the abstract's shared opening followed by the blue
  "Branch B1", "B1, add only if H3 passed …" and "Branch B2" boxes. Placeholders are red.
- **Page 7** (introduction): the "Branches B3–B7" box with inline B3…B7 tags on the
  sub-sentences, and the contribution list below it.
- **Page 50** (discussion §6.2): a "Branch B3" box with the nested "B3 — if audio failed" and
  "B3 — if tabular failed" boxes, then the B3 text that follows them, still inside the parent
  box.
- **Page 20:** Table 1 takes its caption from "**Table 1. …**" and is typeset in
  `\footnotesize`; it is the 9-column table that still overflows slightly.
- **Page 37:** green template boxes (T-G-9, T-G-10, T-H1-0, T-H1-1 with its guard) with red
  `{{field}}` placeholders.
- **Page 45:** the framed F2–F4 stubs. F2 is numbered Figure 2, because F1 is the
  introduction's diagram placeholder.

## Conversion problems, per draft

Two lists per draft: what pandoc mangled, or would have mangled, and the conventions that should
be normalised. **Fixed in build** means build.py works around the problem now, but another
markdown tool would still trip on it.

### All drafts

- **Hand-written heading numbers.** build.py strips them, lets LaTeX number the headings, and
  checks that the two agree. They agree everywhere except results-template §5.4.1. `7.0` and
  `D.0` starts work through `\setcounter{…}{-1}`.
- **Cross-references are plain text** ("§4.2.3", "Appendix D.1.4", "Figure F3"), with no
  `\ref` and no hyperlinks. Internal-document references such as "07 D9", "prereg §10.7" and
  "ledger Entry 6" point to files an arXiv reader will not have; that is an M7 normalisation.
- **Mermaid:** the 7 diagrams in paper text (intro 1, methods 1, threats 1, appendix A 2,
  appendix D 2) are grey placeholder boxes that carry `accTitle` and `accDescr`. The
  discussion's "Reading aid" diagram sits in front matter and is dropped.
- **Unicode** Greek letters and maths in prose (μ, ρ̂, ≥, ×, ◆, ◇, ²…): 45 characters are
  declared for pdflatex. Combining accents (ρ̂) are folded into `\hat{}`. Nothing is unmapped.
- **Pipe tables** are all written `|---|---|`. pandoc would give every column the same width,
  so the separators are rewritten from the content (fixed in build).
- The extent of a **branch alternative** uses three conventions: a blockquote below the marker
  (introduction, abstract), plain paragraphs up to the next comment line (discussion,
  conclusion), and a nested single-paragraph conditional (discussion). Marker notes are free
  text, so build.py classifies them by their first words ("if" makes a conditional, "splice" a
  splice). **Normalise:** one convention with explicit ends, e.g. `<!-- B3 -->…<!-- /B3 -->`
  (build.py already honours a closing `<!-- /B… -->`), and a short controlled vocabulary,
  e.g. `<!-- B1 if=H3-pass -->`, `<!-- B5 splice -->` and `<!-- U1 -->`, with the explanation in
  a separate comment.

### abstract

- **Convention:** the paper text, meaning the shared opening and every block, is blockquoted.
  Unquoted text (headings, the U-section's explanation, the word-count table) is a note.
  build.py keeps only the quoted text, so 30 unquoted lines are dropped. This rule applies only
  to the abstract. In the introduction a blockquote means "alternative".
- **Long marker notes become box titles**, such as the B1 conditional's three-clause
  instruction. Readable, but noisy.
- **arXiv's abstract field is plain text.** The `\citep{costa2026drive}` must become
  "(arXiv:2610.02344)" on submission.
- The splice sentences "B5 splice" and "B2 + U1 splice" select correctly under
  `--branch B1,B5`.

### introduction

- **Co-occurring branches cannot be selected cleanly.** The B5 and B7 sub-sentences live inside
  the B3–B7 group, after a preamble ("The bridge is not established as a whole…") that is false
  beside B1 or B2. So `--branch B1,B5` prints B1 plus that preamble. **Normalise:** separate B5
  and B7 splice sentences, as the abstract has.
- **An editorial instruction sits inside paper text.** "Keep the sentence of each branch below
  that applies (more than one can), and delete the rest." prints in every view. Move it into the
  marker comment.
- **A marker instruction cannot be automated.** "B1 only: add item 6 and change "five" to
  "six"": item 6 merges into the list under `--branch B1`, but "five" stays. Reword so the
  count needs no edit.
- The "### Figure 1 (draft schematic…)" heading plus its mermaid block is folded into one
  placeholder box. It is not a LaTeX figure, so it has no number or caption; main.tex sets the
  figure counter so that F2 prints as Figure 2.
- A bare ID in prose ("that 2609.31680 reports") is not a citation, and it should become one.

### related-work

- **New construct, a pinpoint citation:** ``[arXiv:2609.35473, `garridomunoz2026handwritten`, Appendix B.3]``
  becomes `\citep[Appendix B.3]{…}` (handled).
- Footnotes (`[^grid-search]`, `[^prereg-count]`) convert correctly to `\footnote`.
- "## Positioning summary (for the introduction's contribution paragraph)" is dropped as a
  non-paper note. Confirm that this is intended.
- The parenthetical "(arXiv:2611.05577, discussed in this subsection)" in a footnote stays as
  text; it is not a citation.

### methods

- **Mangled (fixed in build):** Table 3, row V5, writes `$p_{\mathrm{tgt}} = 1 - $ context
  ratio`. The space before the closing `$` makes pandoc read both dollars as literal text, and
  the escaped `\mathrm` was the first fatal compile error. **Fix the draft:** for example
  `$p_{\mathrm{tgt}} = 1 - {}$ context ratio`, or put the whole expression in math.
- Table 1 has **9 columns**. It still overflows by up to 15.7 pt in `\footnotesize`. It needs
  shorter cells, or a split, at M7.
- Eq. (2) overflows by 3.3 pt.
- The "**Table N. …**" captions (3) become real `\caption`s. The θ\* table, introduced as
  "**The filed thresholds and predictions** (…)", has no number and stays uncaptioned.
- Equation numbers come from `\tag{N}`, and the text says "Eq. 2" by hand. There is no
  `\label`/`\eqref`.

### results-template

- **Mangled (fixed in build; content was silently lost before the fix):** list items written
  `- [if C6 ∈ `◆deciding_controls`]: "…"` are link reference definitions in markdown. pandoc
  **deleted** those lines, e.g. the C-H5 clause "The one-epoch diagnostic ties or beats μ…",
  and turned the next `[if …]` into an empty link. 7 lines in the kept sections are affected,
  and more in §8–§9. **Fix the draft:** `- *If …*: …` or `- \[if …\]: …`.
- **It is a fill-in specification, not prose.** Kept: the `## N. §5.x` sections. Dropped: §0
  (how to fill), §1 (field dictionary), §8 (Appendix C templates), §9 (tree and abstract
  sentence templates), §10, §11 and the closing note. Inside the kept sections, each `**T-…**`
  or `**C…/Clauses…**` paragraph opens a green box titled with its ID (41 boxes). The filler
  preambles ("**Decision order in code**", "**Control names**" and section intros, 66 lines)
  are dropped. Guards and UNRESOLVED notes stay visible inside the boxes, on purpose. If §8 or
  §9 should appear (Appendix C, Discussion), they need their own placement.
- **Double numbering** in headings, as in "## 2. §5.1 The benefit grid — Figures F2 and F2b":
  build.py takes the § number. "### 5.1 Anchor OK" under §5.4 keeps the template's own
  numbering and does not match LaTeX (5.4.1).
- 186 `{{field}}` placeholders, including `{{◆…}}`, `{{◇…}}` and `{{is|are}}`, render as
  red `\tbd`.

### discussion

- **Implicit block ends.** Blocks are plain paragraphs that run until the next marker. Nested
  conditionals ("B3, if audio failed", "B6, if it is audio") are single paragraphs placed
  directly under the marker with no blank line, followed by text common to the parent branch.
  build.py treats a conditional inside a parent block as one paragraph. A two-paragraph
  conditional would be cut. **Normalise:** use closing markers.
- An **instruction-only marker** ("B1, if H3 failed: through interactions, add the B5 block;
  through the ordering, U6") has no text. It is shown as a box with a one-line note.
- An inline instruction comment ("<!-- if the errors stayed inside the envelope, use U7 instead
  of the two sentences before this marker -->") is dropped by pandoc and does not appear in the
  PDF.
- The list items in §6.5 with inline markers (`- <!-- B4 --> …`) are handled: tagged in the
  `all` view, kept or dropped whole under a branch selection.

### threats-to-validity

- "## 7.0 Overview" prints as 7.0 through the counter reset.
- Threat IDs in headings print twice over ("7.1.1 I1. Compute is matched…"). Consider unnumbered
  `\paragraph`-style threat heads at M7.
- A citation at the start of a line followed by ":" (``[arXiv:2610.02344, `costa2026drive`]:``)
  would be a link reference definition. It works only because build.py converts citations
  before pandoc runs; it is fragile for any other tool.

### conclusion

- Each block is a single paragraph with no blockquote. The last U-block (U8) ends only because
  a non-branch comment, `<!-- ALL BRANCHES: the closing paragraph -->`, follows it. Without that
  comment the closing paragraph would be swallowed into U8. **Normalise:** use closing markers.

### appendix-preregistration

- 6 inline editorial comments (`<!-- USER DECISION: … -->`, `<!-- LEDGER NOTE: … -->`) would
  be dropped silently by pandoc. build.py shows them as small orange `\editnote`s, because they
  are open decisions.
- Its bash code block contains `[[TBD: release URL]]` and hashes. It is typeset as wrapping
  `Verbatim` (fvextra), and the placeholder stays literal inside the code.
- Its table of 64-hex hashes overflowed by 207 pt before the build added break points every 8
  hex digits inside `\texttt`.
- The gantt chart and the self-certification flowchart are placeholders.

### appendix-reproducibility

- Pipe tables inside list items (indented) convert correctly. One overflowed at natural width
  until the build switched to pandoc's 72-column rule, which makes wide tables wrap.
- 13 tables, two mermaid diagrams (placeholders) and 33 placeholders.

## Resource use

Every pdflatex and latexmk run went through `nice -n 10`, one build at a time; a full `make`
takes about 8–30 s of CPU. Python ran only through the worktree's uv venv with
`CUDA_VISIBLE_DEVICES=` empty. MemAvailable was 21–23 GB throughout. Nothing touched the GPU or
the main checkout.
