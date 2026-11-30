### 6.3 A second check: every abstract assembly fits 250 words

Layering trades seven fixed abstracts for assemblies, so the word budget has to be checked over
every assembly the framings allow. `scratchpad/V1/abstract_words.py` (stdlib only; it reads
`drafts/abstract.md` and no result) counts each blockquote block and enumerates the assemblies:
which headline; whether B7 can sit beside it; which chain blocks; which H3 block. It then
applies the abstract's overflow steps in order: (a) drop B8 and the B7 cause conditionals; (b)
merge two or more chain blocks into the combined block; (c) shorten the release sentence. Run on
2026-11-30, its output was:

```text
block words: opening 104, conf 28, release 21, B1 42, B1-held 19, B1-open 18, B2 41, B2-C6 19, B6 11, B6-rank 27, B6-sign 18, B6-nh 15, B7 19, B7-exc 8, B7-win 15, B3 29, B4 27, B0 15, chain 24, B9 21, B5 21, B8 9
| Headline | Assemblies | Smallest (no chain, B7 or H3 block) | Largest as written | Largest after the overflow steps | Steps needed |
|---|---|---|---|---|---|
| B1 held | 3 | 214 | 235 | 235 | - |
| B1 open | 21 | 213 | 305 | 249 | -,a,ab,abc,ac |
| B2 | 24 | 194 | 286 | 250 | -,a,ab |
| B2 + C6 | 24 | 213 | 305 | 249 | -,a,ab,abc,ac |
| B6 rank | 96 | 191 | 317 | 249 | -,a,ab,abc,ac |
| B6 sign | 24 | 182 | 274 | 247 | -,ab |
| B6 neither | 84 | 164 | 290 | 249 | -,a,ab |
| B6 neither, held | 12 | 179 | 234 | 234 | - |
worst assembly after the overflow steps: 250 -> FITS
```

So the largest assembly is 250 words after the overflow steps. Any edit to an abstract block
needs the script re-run.

---

