# Related-work revision r4, 2026-12-03

Branch `paper/related-work-r4` (from main e9f3519). Paper and literature work only; no result
file was opened. Calls: arXiv Atom API, keyless, generic User-Agent, at least 4 s apart.

## What changed

| File:line | Change |
|---|---|
| `docs/paper/drafts/related-work.md:61-68` | New "Additions of 2026-12-03" provenance paragraph in the status header. |
| `docs/paper/drafts/related-work.md:140-145` | §2.2, after the `rico2026cross` sentence: SupplyChain-JEPA (arXiv:2611.40608†), two sentences. A measured benefit in one domain; its abstract states no prediction of it. |
| `docs/paper/drafts/related-work.md:443-451` | §2.5, end of the rigour-norms paragraph: Persistence Floors (arXiv:2611.39709†). Our Arm R is described as a reference of the same kind (untrained encoders, a floor fixed before training); the object differs and it predicts no pretraining benefit. |
| `docs/paper/drafts/related-work.md:496` | §2.6 body: "133 papers" becomes "152 papers", with "run on 2026-12-03". |
| `docs/paper/drafts/related-work.md:512-527` | §2.6 footnote `[^prereg-count]`: date 2026-12-03, 152 entries, 88 keyword hits, JEPA in one; the 2026-11-30 figure (133; 80; 1) kept as provenance with its time of day. |
| `docs/paper/references.bib:3,6-7` | Header comments (109 entries). |
| `docs/paper/references.bib:867` | `surazhsky2026persistence` (2611.39709). |
| `docs/paper/references.bib:1077` | `zhang2026supplychain` (2611.40608). Both entries use the file's `@misc` style. A scratch `bibtex` run on both keys gave no warnings. |
| `docs/paper/drafts/reports/2026-12-03-rw-r4-verify.xml` | Raw feed for the two IDs. |
| `docs/paper/drafts/reports/2026-12-03-r9-recount.xml` | Raw feed for R9. |

Titles, authors, versions and dates come from the verify XML: both papers are v1.
2611.39709v1 (Surazhsky, Elovici, Brafman; cs.LG; published 2026-11-29) and 2611.40608v1
(Zhang, Lin, Zhan, Wang, Teo; primary cs.AI; published 2026-11-30).

## Verification XML sha256

- `2026-12-03-rw-r4-verify.xml`: `13f6940ba50ee13b8a3d878d0fe0c7501c835466b3bb6d5b6285409169bd29ed`
  (totalResults 2, feed updated 2026-12-03T09:49:40Z).
- `2026-12-03-r9-recount.xml`: `fcf85eb4a1b92317feb7cca6dfa664de3494a9d8f836086f16c96bc9f3277138`
  (feed updated 2026-12-03T09:49:49Z).

## R9 re-count

- Query: the addendum §4 R9 string verbatim, `max_results=200`, `sortBy=submittedDate`,
  `sortOrder=descending`, sent with `curl -G --data-urlencode`.
- `opensearch:totalResults` = **152** (old figure: 133). 152 entries returned, so total <= 200
  and no paging was needed.
- Regex: 152 of 152 abstracts match `pre-?regist` (case-insensitive); 0 mismatches.
- Entry `published` dates run from 2026-11-01T03:02:16Z to 2026-11-30T23:29:08Z, so the window held.
  The latest ID is 2612.00544, which was submitted on 30 November and numbered in December.
- Keyword hits (title or abstract; `\bLLMs?\b|language model|agent|\bVLMs?\b|vision[- ]language|\bGPT`):
  88 case-sensitive, 92 case-insensitive. The footnote uses 88. JEPA (`\bJEPA\b`): 1.
- Why the figure moved: the 2026-11-30 run was at 09:57Z (integration report), before that day's
  submissions had closed. 7 of the 152 were published after 09:57:24Z on 30 November. The other 12
  of the 19 are not traced; later indexing is the likely cause.

## Not done, or to note

- The old "80" keyword count (and the addendum's "87") used regexes whose exact flags were not
  recorded. 88 is not like-for-like, and the footnote says only "a keyword match".
- The footnote's phrase "in its title or abstract" became "in its abstract", because the regex
  check ran on abstracts only. The claim is now narrower and verified.
- SupplyChain-JEPA: the abstract does not say "tabular", so the sentence says "operational
  supply-chain datasets and simulators". The comparator is "a conventional baseline", not a
  random-init or scratch arm, so it is not placed beside the grid-instance papers in §2.5.
- Full texts were not read; each sentence rests on the fetched abstract.
- The addendum (`related-work-addendum-2026-11-30.md`) still says 133 as the historical record; not edited.
- The grid-claim search footnote (2026-11-30) was not re-run; out of scope.

## Fix round 1

Review: `.superpowers/sdd/2026-11-19-phase3-grid-stack/review-rw-r4.md` (APPROVE WITH FIXES, 0
Critical, 2 Important, 4 Minor). All six applied. The Entry 19 ruling the reviewer could not check
is confirmed by the coordinator ("Two hits go to related work: arXiv:2611.39709 and
arXiv:2611.40608", gate ledger ~l. 2798); the draft text already says so.

| Finding | Change |
|---|---|
| I1 | §2.2 (`related-work.md`, SupplyChain-JEPA sentence): "a measured benefit" replaced by "a measured gain over a conventional baseline in one domain. Its abstract does not say the baseline is an un-pretrained (scratch) arm, and it states no prediction of the gain." |
| I2 | §2.6 footnote: "on the same keywords" removed. The footnote now gives today's regex and case setting (title and abstract, case-sensitive: `\bLLMs?\b\|language model\|agent\|\bVLMs?\b\|vision[- ]language\|\bGPT`) and says the 2026-11-30 count of 80 used an unrecorded regex, so 80 and 88 are not comparable. "Most" in the body still holds: 88 of 152 is 58% (92 case-insensitive). |
| M1 | §2.5: the invariance claim is scoped to "across three models on one encoder family". |
| M2 | §2.5: "a reference of the same kind" became "plays a similar role", and Arm R is glossed ("the random-initialisation arm of Methods §4.3.1 (the encoders at step 0, never trained)"). |
| M3 | The string sent was the bracketed `submittedDate:[… TO …]` form (the shell variable held brackets, sent through `--data-urlencode`). arXiv echoes it with quotes in the feed title and link, so this is its normalisation. A fresh call today (max_results=1, scratch only, not saved) with the bracketed string echoed the quoted form again and returned totalResults 152. The footnote's bracketed string stands. |
| M4 | The §2.6 body line (was 106 characters) is re-wrapped, and the `references.bib:3` header comment is split to two lines. |
