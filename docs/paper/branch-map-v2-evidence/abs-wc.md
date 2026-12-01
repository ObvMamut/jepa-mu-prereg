Fixed parts: the shared opening has **104 words**, the confirmatory sentence **28** and the release
sentence **21** (7 when shortened). Blocks: B1 42, with chain held 19 or chain open 18; B2 41, with
control C6 19; B6 11, with rank only 27, sign only 18, or neither-and-held 15; B7 19, with a cause
conditional 8 or 15; B3 29, B4 27, B0 15, combined chain block 24; B9 21, B5 21, B8 9.

A script enumerated every assembly the framings allow: which headline, whether B7 can occur
with it, which chain blocks, and which H3 block. It applied the overflow steps in order. The
script is `scratchpad/V1/abstract_words.py` (reported in `branch-map-v2.md` §6); its output:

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

Every assembly fits after the overflow steps; the largest is exactly 250. Steps: "-" = none
needed; a, b and c as listed under *How to assemble it*. Any edit to a block changes these
counts, so re-run the script after editing.
