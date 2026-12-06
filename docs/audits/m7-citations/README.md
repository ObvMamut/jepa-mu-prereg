# M7 citation re-verification (2026-12-06)

The project rule: every arXiv ID or DOI cited anywhere must have been verified by fetching it. M7 re-fetches all of them
before submission. Result: 109 of 109 bib entries resolve and match; one author list was corrected (see below).

## What was fetched, when, how

| file | UTC | what |
|---|---|---|
| `arxiv-batch-01.xml` | 2026-12-06T18:59:41Z | arXiv Atom API, `id_list` of 50 IDs (sorted), `max_results=50` |
| `arxiv-batch-02.xml` | 2026-12-06T18:59:46Z | the next 50 IDs |
| `arxiv-batch-03.xml` | 2026-12-06T18:59:50Z | the last 9 IDs |
| `arxiv-v1-of-changed-entries.xml` | 2026-12-06T19:00:20Z | `id_list=2611.27299v1,2611.22537v1,2611.18868v1`, the three entries whose latest update is newer than the bib's 2026-11-30 fetch, to see what changed |

- Endpoint: `http://export.arxiv.org/api/query?id_list=<ids>&max_results=<n>`, plain HTTP GET from the Python standard
  library (`urllib`), at least 4 s between calls, User-Agent `citation-check/1.0 (arXiv Atom API client)` (no personal
  details). Responses are stored byte for byte; `fetch-log.json` has the URLs, statuses (all 200) and sizes.
- `fetch_arxiv.py` is the fetch script (reads the IDs from `references.bib`). `check_citations.py` is the offline
  comparison; it reads the archived XML and writes `citation-check.csv` (one row per bib entry).
- **DOIs: none.** No DOI appears in `references.bib` or in any draft (`grep -i "doi"` finds only the name "Doina" in an
  author field), so there was nothing to resolve through doi.org.

## What was checked

1. Collection: every `[arXiv:ID, \`key\`]`, `[arXiv:ID]`, `[arXiv:ID†]` and `[arXiv:ID; arXiv:ID]` group, split per
   segment so each ID pairs with its own key, plus every bare `dddd.ddddd` string, in all drafts. The typeset set is the
   `Draft(...)` list of `docs/paper/latex/build.py`: abstract, introduction, related-work, methods, results (typeset as
   the results part), discussion, threats-to-validity, conclusion, appendix-preregistration, appendix-reproducibility.
2. Each cited key exists in the bib; its entry carries the same ID. Each cited ID is in the bib.
3. Per bib entry against the API: the ID exists; no "withdrawn" in title, comment or abstract opening; title equal after
   normalising case, whitespace, LaTeX braces/commands and accents; the first author's surname; the full author list
   (count, and surname and given name in order); the year equals the year of the first version's `published` date;
   primary category; the latest version number.

## Results

- 216 citation instances over all drafts (including the reviews and the addendum), 94 distinct IDs and 56 distinct keys
  cited in the typeset drafts, 109 bib entries. 0 IDs missing from the bib, 0 keys missing, 0 key/ID mismatches.
- 109 of 109 exist; none withdrawn; 109 title matches, 109 first-author matches, 109 year matches; 109 primary
  categories match.
- Latest versions: v1 x 64, v2 x 24, v3 x 18, v4 x 3.
- The 15 bib IDs not cited in any typeset draft are cited only in `related-work-addendum-2026-11-30.md` (not typeset).
  They stay in the bib, as the bib's header scopes it to the outline and all drafts.
- **2610.02344** (Drive vs. Decay, the paper under test): latest version **v1**, submitted 2026-10-01T18:16:38Z, last
  updated the same instant; comment "Accepted at NeurIPS 2026 (Main Track)". Unchanged since the gate ledger tracked it.

## The one fix

`yang2026re` (2611.27299, Re-JEPA): the bib lacked an author. The API's current (v2, updated 2026-12-03) author list has
15 authors, with **Dalong Du** between Xiaodong Yang and Zongheng Guo; v1 (archived above) has 14, so the bib was right
when it was fetched on 2026-11-30 and went stale on 2026-12-03. `references.bib` now lists the v2 authors. Title, year
(2026, first version 2026-11-20) and the key are unchanged. Two other entries (2611.22537, 2611.18868) also have a v2
newer than 2026-11-09; their titles and author lists in v2 still match the bib.
