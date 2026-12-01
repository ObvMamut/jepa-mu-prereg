# V1 report: branch map v2, and applying it to the paper drafts

**Status: DONE_WITH_CONCERNS.** The concerns are listed in the last section.

Written 2026-11-30, during P4 and before any final result. While writing, I read no
`results/results.csv` value, no `results/interim/` report, no `runs/*/` metric and no
`results/derived.csv` value. The only data quoted are P0 facts from `prereg/predictions-v1.csv` and
`exploratory-plan.md` (E1 bound, E3 re-draw). No GPU was used, and nothing was written to the main
checkout. No git command was run that changes the worktree.

## 1. Files touched

All of them are in W = `.claude/worktrees/paper-drafts`. They are uncommitted; the controller
commits.

- `docs/paper/branch-map-v2.md`: new, 832 lines.
- `docs/paper/outline.md`: §2 abstract, §3.1 rows 1, 3, 5.4–5.6 and 6, §4 replaced by the
  framings, F3–F7 statistics, §7 items 4, 11 and 12, venue wording, title table, Flag 5.
- `docs/paper/drafts/introduction.md`
- `docs/paper/drafts/abstract.md`
- `docs/paper/drafts/discussion.md`
- `docs/paper/drafts/conclusion.md`
- `docs/paper/drafts/results-template.md`

Scratch artefacts are in `scratchpad/V1/`. **The scratchpad is ephemeral; please keep copies of
the scripts.** They are cited from the map and the abstract.

- `enumerate_map.py`: the coverage proof.
- `abstract_words.py`: the abstract's word budget.
- `check_markers.py`: parses every marker with `build.py`'s own parser, read-only.
- `p0_facts.py`: the W2 and W4 P0 facts.
- Their outputs, in `coverage-output*.txt` and `abstract-words-output2.txt`.

## 2. The framings

There are **ten labels, B0–B9, in four layers**, plus an unlabelled "held" chain clause. Variants
are conditionals inside a framing. They are not new framings.

| Layer | Framing | Trigger (code) | Tree rows | Variants |
|---|---|---|---|---|
| A headline (exactly one) | **B1** positive | H1 = H2 = H5 = pass | 3 | if chain held in every domain (gauge, with dimension limit); if chain open (no gauge) |
| | **B2** added value not established | H1 = H2 = pass, H5 ≠ pass | 4 | if one-epoch parity (H5 falsified, C6 among falsifiers); otherwise (H5 falsified by other controls, or not supported); C1–C3 / C4–C5 sub-conditionals |
| | **B6** mixed | not (H1 = H2 = pass) | 5 | rank only; sign only; neither; neither + chain held |
| B sign testability | **B7** H2 underpowered (only beside B6) | H2 = underpowered | — | noise (median `delta_se` > 1.5 pt); size (within plan); scoring (domain trigger only) |
| C chain (per domain) | **B3** L1 fails | `localizing` = scoping_null | 1 iff anchor OK | anchor OK; anchor not OK / None; audio; tabular; H1 or H2 passed |
| | **B4** L1 holds, L2 fails | `localizing` = mechanism_null | 2 | L1 held in all three (study-level sentence); audio; H1 or H2 passed |
| | **B0** chain open | L1 or L2 indeterminate/undefined, or mediation fails/undefined | — | `mu_beats_trajectory` flag |
| | held | L1, L2 hold, mediation holds/uninformative | — | — |
| D factorisation (exactly one) | **B9** H3 pass | H3 = pass | — | — |
| | **B5** interaction-dominated | `interaction_dominated` | 6 | — |
| | **B8** H3 otherwise | not_supported / not_estimable / falsified by ordering | — | ordering clause |

Every positive framing (B1, B2, B6-rank, the B1 gauge and B4's L1 statement) carries the dimension
qualifier "μ's count, which at our initialisation orders cells as their mode dimension does". It
is stated as established before any result (`exploratory-plan.md` §3, 2026-11-30). B6-sign carries
the hedged contrast that f is not a dimension ordering by construction. The full headlines,
claims, non-claims and licensing prereg text are in `branch-map-v2.md` §3.

## 3. Coverage proof

`scratchpad/V1/enumerate_map.py` is stdlib-only and reads no results. It was re-run at the end of
the session with `CUDA_VISIBLE_DEVICES= nice -n 19 uv run --frozen --offline --no-sync python -I
-B`, and its output is byte-identical to the copy pasted in map §6.2:

```text
per-domain states: 64 raw -> 24 classes; reduction exact: True
chains: 2,600 multisets of 3 classes = 262,144 ordered raw triples (every predicate reads the domains through any/all, so order is irrelevant)
group sizes: headline x chain 655,200; sign testability 12; factorisation 13
full product covered: 102,211,200 combinations of classes

[1] exactly-one checks (violations, must all be 0):
    layer A not exactly one: 0
    variant A not exactly one: 0
    layer B not exactly one: 0
    layer D not exactly one: 0
    clause not exactly one: 0
    C-HELD != chain_held: 0

[2] tree trio (violations, must be 0):
    not exactly one of rows 3/4/5: 0

[3] framing -> tree rows that always / sometimes co-occur:
    B1                    always [3]       sometimes [1, 2]
    B1-held               always [3]       sometimes []
    B1-open               always [3]       sometimes [1, 2]
    B2                    always [4]       sometimes [1, 2]
    B2-C6                 always [4]       sometimes [1, 2]
    B2-other              always [4]       sometimes [1, 2]
    B6                    always [5]       sometimes [1, 2]
    B6-rank               always [5]       sometimes [1, 2]
    B6-sign               always [5]       sometimes [1, 2]
    B6-neither            always [5]       sometimes [1, 2]
    C-HELD                always []        sometimes [3, 4, 5]
    C-LOCAL               always []        sometimes [1, 2, 3, 4, 5]
    clause B3-anchored    always [1]       sometimes [2, 3, 4, 5]
    clause B3-unanchored  always []        sometimes [2, 3, 4, 5]
    clause B4             always [2]       sometimes [1, 3, 4, 5]
    clause B0             always []        sometimes [1, 2, 3, 4, 5]
    clause HELD           always []        sometimes [1, 2, 3, 4, 5]
    B9                    always []        sometimes []
    B5                    always [6]       sometimes []
    B8                    always []        sometimes []

[4] report cases: combinations hit, and hits outside the assigned framing/variant:
    U1      layer A -> B2       B2-other         hits       12  outside 0
    U2      layer A -> B2       B2-other         hits       36  outside 0
    U3      layer C -> C-LOCAL  B0               hits  273,168  outside 0
    U4      layer C -> C-LOCAL                   hits  224,784  outside 0
    U5      layer A -> B6       B6-neither       hits      336  outside 0
    U6      layer D -> B8                        hits        7  outside 0
    U7      layer B -> B7       not B7-noise     hits        3  outside 0
    U8      layer C -> C-LOCAL  B3+B4            hits   63,504  outside 0
    S-C1    layer A -> B1       B1-open          hits    2,936  outside 0
    S-C2    layer C -> C-LOCAL  B4               hits  136,080  outside 0
    S-C3    layer A -> B6       B6-rank          hits  140,400  outside 0
    S-C4    layer C -> C-LOCAL  B3               hits  367,920  outside 0
    S-B3    layer A -> B2       B2-other         hits   31,200  outside 0
    D1      layer C -> C-LOCAL  B3-unanchored    hits  245,280  outside 0
    D5      layer A -> B6       B6-rank          hits   93,600  outside 0

[5] identities (violations, must be 0):
    B1 <=> row 3: 0
    B2 <=> row 4: 0
    B6 <=> row 5: 0
    B3 anchored <=> row 1: 0
    B4 <=> row 2: 0
    B5 <=> row 6: 0
    chain held but row 1 or 2: 0
    B7 without B6: 0

variant counts (headline x chain group; B and D groups):
    B1-held 3, B1-open 7,797, B2-C6 15,600, B2-other 31,200, B5 3, B6-neither 327,600, B6-rank 163,800, B6-sign 109,200, B7-noise 2, B7-scoring 2, B7-size 2, B8 7, B9 3, tested 6

RESULT: PASS
```

## 4. Abstract word budget

The layering turns seven fixed abstracts into assemblies, so `abstract_words.py` enumerates every
assembly the framings allow and applies the abstract's overflow steps:

- (a) drop B8 and the B7 cause conditionals;
- (b) merge two or more chain blocks into the combined chain block;
- (c) shorten the release sentence.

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

The largest assembly is exactly 250 after the overflow steps. Any edit to an abstract block needs
the script re-run.

## 5. Marker check against `build.py` (read-only)

`check_markers.py` imports `docs/paper/latex/build.py` and calls `parse_marker` on every marker
line. It writes nothing; the build itself was not run, because it writes to the shared
`latex/build`.

- Every marker in the abstract, introduction, discussion and conclusion parses: 0 unparsed.
- Base blocks parse as `alt`, and variants as `conditional`.
- The abstract's combined chain block parses as a conditional on {B0, B3, B4}.
- B0, B8 and B9 are not in `BRANCHES` (line 45). See the requests in §10.

In the introduction, discussion and conclusion, every open marker has its close (an awk check: no
unclosed, stray or heading-straddling block).

## 6. Review r2 items

| Item | Where | Fix |
|---|---|---|
| X1 (Major) | intro | The failure sentence now reads "evidence about the theory's extension and about our estimator, which the design cannot separate (§7.2, threat C1) … says which link failed, not why". |
| X2 (Major) | outline, intro | Every "only" is removed. Every "first" carries "to our knowledge" and is tied to the gate-4 sweep (outline Flag 5; discussion §6.1 states the search). |
| F1 (Major) | abstract, outline §2, conclusion, results template T-AB | A shared confirmatory sentence states both verdicts first, before any secondary result (pr:1933-1934). A positive result is claimed only under B1/B2 (pr:1943-1944). |
| F2 (Major) | all drafts, map B2 | B2 names the deciding controls every time. The one-epoch reframe is used only on parity (H5 falsified with C6 among falsifiers). The split differs from r2's proposal (open question 2). |
| F3 (Minor) | outline B1, intro | B1 = tree row 3 exactly. The chain is a conditional ("if chain held" / "if chain open"), not part of the trigger. |
| F4 (Minor) | outline §7 item 4 | The prereg's corrected sentence (pr:955-959). |
| F5 (Minor) | outline F7 | Δρ_c = ρ_pooled(\|U\|) − \|ρ_pooled(c)\| (pr:1584). |
| O1 (Major) | outline §2, intro, abstract | The comparator is fixed: "against other pretraining objectives, often absent"; "consistent gains over training from scratch for some backbones". |
| O2 (Major) | B4 everywhere, B5 | "We find no support", not "ruled out"; "leading" is dropped. B5 uses W4's sentence, not "structurally incapable". |
| W1 (Major) | every H5-pass and B1 text; results template T-H5-2 | The W1 sentence, plus the dimension fact and exploratory analysis E1. |
| W2 (Major) | everywhere | \|U\| for H1, H4, H5 and the global gate; f for H2; T_b for H3b; "μ" only for the theory's quantity. The W2 sentence (Spearman(\|U\|, f) 0.22 / −0.43 / 0.77) goes with every split verdict. |
| W4 (Major) | intro limits, abstract B5, discussion B5, conclusion B5, results template T-H3-1(a) | The W4 sentence. The old template clause "a factorized μ cannot predict an interaction pattern" is replaced. |
| W7 (Minor) | discussion §6.1, B9, B8; outline B1 | T_b's ordering against \|U\|'s; the mechanism sentence only under B9. |
| W9 (Minor) | outline §7 | Items 11 (I2) and 12 (I3) added. |
| X13, O4, O5, O16, O17, O18 (Minor/Nit) | intro | §5 → §4.6; "We take as a working hypothesis …"; the checkpoint-selection asymmetry sentence with threat I2; "63 arXiv submissions mentioned JEPA … (Appendix D; gate ledger Entry 11)", verified against the ledger at worktree HEAD (q8, 63 hits, Entry 11); "a readout not chosen on test scores"; "a small JEPA study". |
| X3 (Minor) | outline §3.1 row 3 | "Equivalent knobs" is attributed to the RQ, and the source's "distinct mechanisms" is quoted. Mask ratio and predictor scale both move the init-time count. The gloss is confirmed 2026-11-19 under delegation (Methods §4.2.11). |
| X4 (Minor) | intro status | Already current: the full-text read of 2026-11-30 is cited. The related-work part of X4 is not my file. |
| W8 | — | Not used. V3's example was not needed, so no W8 example appears in any of my files. |

The other r2 items concern files I do not own: methods, related work, threats and the appendix.

## 7. Where every U, S-C, S-B3 and D case lands

| Case | Framing |
|---|---|
| U1 | B2, otherwise (names the falsifiers; no one-epoch wording) |
| U2 | B2, otherwise ("ahead by less than the margin"; never "ties") |
| U3 | B0 (L1 indeterminate/undefined conditional) |
| U4 | chain layer: B3 / B4 clauses, with their "if H1 or H2 passed" conditional, beside any headline |
| U5 | B6, if neither, plus the "both links held" conditional |
| U6 | B8 (ordering-clause conditional) |
| U7 | B7, size variant (SEs within plan) |
| U8 | chain layer: B3 and B4 clauses together; no study-level B4 sentence |
| S-C1 | B1, if chain open |
| S-C2 | B4, per-domain clause only |
| S-C3 | B6, if rank only |
| S-C4 | B3 anchor conditionals (ruling C4) |
| S-B3 | B2, two variants |
| D1 | B3, if anchor not OK (H4 verdict only, no scoping claim) |
| D2 | B3 (both readings) |
| D3 | §4 priority rule |
| D4 | B4 (O2 wording) |
| D5 | B6, if rank only |
| D6 | §4 universal non-claims |
| D7 | B9 |
| D8 | B5 (W4 sentence) |
| D9 | B7 noise variants, plus outline §7 item 4 |

The enumeration checks U1–U8, S-C1–S-C4, S-B3, D1 and D5 mechanically. All have "outside 0".

The results template's UNRESOLVED markers B3 and C1–C4 are now marked Resolved, with the ruling or
framing that settles each. They must still be entered in the gate ledger before P7. A1 stays
UNRESOLVED.

## 8. Coordinator corrections

- **H3 is not |U|.** The map, outline, intro and template say H3b reads T_b, and that H3 touches
  |U| only through H1's verdict. A grep for H3 together with |U| finds only those statements.
- **Label hygiene.** A scan of the four paper drafts found one bare "E1" in paper text
  (discussion §6.1), and it is fixed. The template's paper sentences now print "control Ck", and
  §0.3 states the rule. The remaining bare Cn/En are in planning notes, register tables or
  `[[TBD]]` placeholders.
- **The dimension fact.**
  - It is in map §1.1 and §4, outline §2/§4, intro (limits, blocks, gauge, notes), abstract
    (B1, B2, B6-rank), discussion §6.1, B1, B2, B6-rank, B4 and §6.3, conclusion B1, B2 and
    B6-rank, and results-template C-H1-h (attached to the H1 pass) and T-H5-2.
  - It is dated 2026-11-30, before any result. f is hedged as "not a dimension ordering by
    construction".
  - The gauge is described as "here reads a dimension count; that it reads stability beyond
    dimension is not shown".
- **E3.** It appears only where uncertainty is discussed: discussion §6.3 ("The count's
  uncertainty"), results template C-H1-i and C-H2-c, and map §1.1. The wording follows
  `exploratory-plan.md` §5 exactly:
  - median about 4.5 filed SDs, maximum 26.7, over the 20 cells with a nonzero SD;
  - no within-domain |U| ordering changed;
  - no H2 class changed with θ* re-derived, and one knife-edge median cell (`pendigits__b2`) moved
    against the filed θ*.

  The brief said "no H2 class changes". That holds only with θ* re-derived, so I stated both.
- **W8 example.** None is used.

## 9. Checks run, with what they showed

- **Coverage enumeration:** PASS (§3).
- **Abstract budget:** every assembly ≤ 250 after the overflow steps (§4).
- **Markers:** they parse and are balanced (§5).
- **Citations:** every arXiv ID in my seven files is present in `docs/paper/references.bib` (a
  grep loop with no misses). I fetched no new ID.
- **Stale markers:** no `[if …]:` or `[else]:` line at the start of a list item in any of my files
  (20 condition lines converted in the template). No UNCOVERED marker remains. The abstract's "Where the
  uncovered combinations went" table mentions U1–U8 in a note.
- **Priority words:** "the field's only" appears only in notes that record its removal. Every
  priority "first" in paper text carries "to our knowledge".
- **"Proves":** it appears only as "the theory proves its stability results" and in notes that
  record ruling C4.
- **Decimals:** every decimal in the four drafts is a design value, a P0 fact (0.22 / −0.43 /
  0.77, 0.2 %, 0.096, 4.5), a pre-registered power or threshold value, or a section/ID number.
  There are no interim numbers.
- **Corrected while checking:**
  - H4's link thresholds. I had written "ρ ≥ 0.4 for the second link" in several places. The
    code (`secondary.py:707-721`) and pr:1086-1089 say both links hold at ρ ≥ 0.7 and fail below
    0.4. All four sites (intro, outline, map, discussion) now say "each link holds at ρ ≥ 0.7, and
    two correlations of 0.7 do not force the direct one above 0".
  - The one-epoch wording. "Predicted as well or better" overstated a falsification (lower bound
    ≤ 0). It now says "tied |U|: the one-sided lower bound of |U|'s advantage over it was at most
    0", in the intro, outline, abstract, discussion and conclusion.
- **Not run:** `build.py` (it writes the shared `latex/build`), any pytest, and any LaTeX build. So
  I have not confirmed that the drafts typeset.

## 10. Requests for other owners

1. **Controller / build owner:**
   - extend `build.py` `BRANCHES` (line 45) from B1–B7 to B0–B9, so that `--branch B0|B8|B9`
     works. `--branch all` already boxes them.
   - The build's header comment still lists only the old splice/uncovered kinds. The drafts no
     longer use either.
2. **Controller:** enter in the gate ledger, before P7:
   - rulings A3, B3 and C4;
   - the map's resolutions of C1–C3;
   - the B7 cause rule (median `delta_se` > 1.5 pt).

   The results template §11 has rows for them.
3. **Controller:** keep copies of `scratchpad/V1/enumerate_map.py`, `abstract_words.py` and
   `check_markers.py`, for example under `docs/paper/tools/`. The map and the abstract cite them.
4. **V2 (threats):** S2's "≲ 1 pt" should follow the prereg's corrected band (F4, pr:955-959), as
   outline §7 item 4 now does.
5. **V4 (exploratory plan):**
   - the template's T-E1-1 … T-E1-4 copy E1's reading rule verbatim, so please keep them in sync;
   - E1's script must print the `{{e1.…}}` fields the template names;
   - see open question 6.
6. **Owners of `research/question/*` and ED §9:** they are dated records and stay unedited. Their
   stale wording (ED §9 "anchor cell proves our code is sound"; the RQ §5 "H1 holds, H5 fails"
   row) is superseded for paper text by the map, as D1–D9 record.
7. **Methods / figures owners:** `figures.md` F5/F8 and Methods §4.2.7 already agree with ruling
   C4. The scorecard docstring (scorecard.py:53-56) does not, and it stays code. The template says
   it is not paper text.

## 11. Open questions, each with a recommendation

These are map §8.

1. **Should the gauge survive under the dimension fact?** *Recommendation: yes,* but only under
   "B1, if chain held", always with "here the gauge reads a dimension count; that it reads
   stability beyond dimension is not shown". Prefer title T1 over T2; the outline now marks T2
   not recommended.
2. **Where should B2 split?** *Recommendation:* on one-epoch parity (H5 falsified with C6 among
   falsifiers), not on r2 F2's "C6 decided" against "a CPU control decided". C6 "not supported"
   means |U| was ahead of C6.
3. **What decides B7's cause?** *Recommendation:* the median `delta_se` over complete primary
   cells against 1.5 pt, fixed now.
4. **Keep "mixed" when both confirmatory hypotheses fail?** *Recommendation:* keep the prereg's
   word, followed at once by both verdicts.
5. **The RQ's "H1 holds, H5 fails".** *Recommendation:* B6-rank, with the C6 wording only on
   parity.
6. **What if E1 reads "beats"?** This is reachable only with exact ties in d, or with time series
   losing weight. *Recommendation:* print V4's sentence verbatim as exploratory (T-E1-1), with the
   corner condition named. No framing quotes it or relies on it.

**Count: 6 open questions.**

## 12. Concerns

1. **Rule breach (minor, no effect).** One Bash command contained a stray `python3 -`, which
   started the system Python reading stdin. It executed no code and wrote nothing. It hung until I
   stopped it with TaskStop about two minutes later. I then checked that the abstract file was
   intact and that only P4's own `runqueue.py` was running. This still breaks fleet rule 4 (never
   the system Python), and I report it for that reason.
2. **Rulings are provisional.** B3, C4 and A3, and the map's C1–C3 resolutions, are applied in
   the drafts as if confirmed. If the user rules differently at the P4 gate, the B2, B3 and
   anchor wording must change in five files.
3. **The build was not run.** Marker parsing was checked with `build.py`'s own parser, but no
   typeset output was produced or inspected.
4. **The abstract budget is tight.** The largest assembly is exactly 250 words after all three
   overflow steps, so any lengthening of an abstract block needs `abstract_words.py` re-run.
5. **The dimension fact changes the paper's pitch.** Under every outcome, a positive H1 is a
   statement about a dimension ordering. Title T2 ("μ Before You Train") and any gauge marquee
   would overstate it, and the drafts now say so. The user may want to see this before M7, because
   it narrows the strongest claim the paper can make.
6. **Ragged line wrapping.** A few edited intro lines are wrapped raggedly in the source. The
   rendered Markdown is unaffected.
