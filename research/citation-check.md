# Citation verification report

**Date:** 2026-11-09 (after the red-team pass)
**Method:** arXiv Atom API, `export.arxiv.org/api/query?id_list=…` in batches of 50
(7 batches, 3 s sleep between batches, retry with backoff on HTTP 429/503).

## Scope and extraction

- Regex `[0-9]{4}\.[0-9]{4,5}` over every `.md` file under `research/` and `docs/`.
- **326 unique arXiv IDs** extracted (no false positives: every match resolved to a
  real arXiv paper, so none had to be discarded as a non-arXiv number).

## Task 1 — existence check (all 326 IDs)

| Metric | Count |
|---|---|
| Unique IDs checked | 326 |
| Resolved via arXiv API | 326 |
| Unresolved / not found | 0 |
| Title clearly unrelated to usage | 0 |

Every ID returned a canonical Atom entry with a real title and author list. For each
ID, the canonical title was compared against every citing line (file:line context
across all 30 markdown files). All 326 title-vs-usage pairings are consistent —
including the easy-to-confuse cases the corpus itself warns about:

- the three unrelated "T-JEPA"s (tabular 2410.05016, trajectory 2406.12913, remote
  sensing 2610.05731), two "S-JEPA"s (2403.11772, 2606.19398), and the three 2026
  papers named "LeWAM" (2610.12818, 2610.12407, 2609.27455) — each ID is used for the
  correct paper everywhere it appears;
- same-first-author pairs (e.g. Kakati 2610.32562 / 2610.35766, Terver 2512.24497 /
  2602.03604, Nicollier 2609.21656) are attributed correctly.

## Task 2 — deep usage check (IDs cited in docs/ or research/question/)

**82 unique IDs** are cited in `docs/` or `research/question/`. For each, the
canonical title and abstract were compared against the specific claim attached in
every citing line. Spot-verified quantitative attributions (claim ↔ abstract):

- 2607.06639 — "rank read at the grokking transition overstates 3–5×": stated
  verbatim in the abstract.
- 2608.20516 — "probe + rank both read healthy with zero usable instance
  information": stated verbatim.
- 2609.32481 — "19 → 1.5 frozen-target control" and the GPU-type sensitivity claim:
  full abstract fetched separately; "the gap … 19 points on the same kind of GPU,
  closes to 1.5" confirms both the number and the GPU-type caveat.
- 2610.09647 — "rank can rise under degradation": stated verbatim.
- 2610.32067 — random-init / band-power / validation-selected-probe controls: stated
  verbatim.
- 2610.35766 — known-answer test, 9/10 seeds readability drop: stated verbatim.
- 2610.32562 — 0.7M-param encoders, predictor-width readability reversal: stated
  verbatim.
- 2608.10145 — ~$25 independent LeWM reproduction, protocol-dependent result: stated
  verbatim.
- 2606.11387 — staged-promotion protocol with frozen promotion rules: stated verbatim.

**Fixes made: 0.** No wrong attributions were found; the post-red-team corpus is
clean. (Date labels next to IDs follow the paper's v1 announcement date, which can
precede the ID's year-month prefix — e.g. Audio-JEPA 2507.02915 announced 2025-06-25
is correctly labeled "2025-06"; these are not errors.)

**Removals: 0.** No citation had to be removed.

## Task 3 — bibliography

`research/literature/bibliography.bib` generated with **82 BibTeX entries**, one per
ID cited in `docs/` or `research/question/`, built from the API's Atom metadata
(full author list, title, year of v1 publication, eprint), keyed
`<firstauthor><year><shortword>` (e.g. `costa2026drive` = 2610.02344,
`balestriero2025lejepa` = 2511.08544). All keys are unique; key collisions are
resolved by advancing to the next meaningful title word.

## Summary

| | |
|---|---|
| Total unique IDs checked | 326 |
| Resolved | 326 |
| Fixed (before/after) | 0 |
| Removed | 0 |
| Bibliography entries | 82 |
