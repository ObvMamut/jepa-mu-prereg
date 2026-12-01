## 9. The decision tree, the abstract sentence and the framing

**The tree in code** (`scorecard.tree_paths`, scorecard.py:548-562; RD-B10). Every row whose
condition holds is reported, in the table's order. Exactly one of rows 3, 4 and 5 always holds,
so "(no row holds)" (scorecard.py:734-735) cannot occur. The framings of
`docs/paper/branch-map-v2.md` are layered on these rows: rows 3–5 pick the headline, rows 1 and 2
are per-domain chain clauses beside it, and row 6 is one of the three H3 framings. Three framings
have no row: B0 (a domain where the chain stayed open), B9 (H3 passed) and B8 (H3 otherwise).

| Row | Condition in code | Framing (`branch-map-v2.md`) | Layer |
|---|---|---|---|
| 1 | some `h4.localizing[d]` = scoping_null **and** anchor OK = yes | B3, "if anchor OK" | chain clause, per domain |
| — | some `h4.localizing[d]` = scoping_null, anchor OK false or not evaluable (the scorecard's note) | B3, "if anchor OK is false or could not be evaluated" | chain clause, per domain |
| 2 | some `h4.localizing[d]` = mechanism_null | B4 (the study-level sentence only if L1 holds in all three domains) | chain clause, per domain |
| 3 | H1 = pass **and** H2 = pass **and** H5 = pass | B1 ("if both links held in every domain" or "if the chain did not hold in every domain") | headline |
| 4 | H1 = pass **and** H2 = pass **and** H5 ≠ pass | B2 (one-epoch parity only if H5 is falsified with control C6 among the falsifiers) | headline |
| 5 | not (H1 = pass and H2 = pass) | B6 (rank only, sign only, or neither) | headline |
| — | H2 = underpowered | B7 (only beside row 5) | sign testability |
| 6 | `h3.interaction_dominated` | B5 | H3 |

**T-TR-1 · row 1.**
> Tree row 1 holds: L1 fails in {{list}}, and the pre-registered anchor qualifier holds. The
> study reports a theory-scoping null for {{list}}.

- **Mandatory:** C-A-c's T-A-2 sentence (ruling C4): the anchor makes an implementation fault
  less likely but does not rule one out.

**T-TR-1n · the scorecard's note** (scorecard.py:748-754): L1 fails, but anchor OK is false or
not evaluable.
> L1 fails in {{list}}, but the pre-registered anchor qualifier is {{not met | not evaluable}},
> so the tree does not read this as a theory-scoping null. The L1 failure is reported as an H4
> result only (05 §8.1).

**T-TR-2 · row 2.**
> Tree row 2 holds: the mechanism-level null holds in {{list}}.

- *[if L1 does not hold in all three domains]* — append "L1 does not hold in {{list: the other
  domains with their L1 state}}, so the mechanism-level null is scoped to {{list}}." (Resolved,
  C2: B4 is a per-domain clause.)

**T-TR-3 · row 3.**
> Tree row 3 holds: H1, H2 and H5 all pass.

- *[if row 1 or row 2 also holds, or L1, L2 or mediation is not `holds` / `uninformative` in some
  domain]* — append "The mediator chain did not hold in every domain ({{list: domain and state}}),
  so the route of the prediction is not established." (Resolved, C1: B1 "if the chain did not
  hold in every domain".)

**T-TR-4 · row 4.**
> Tree row 4 holds: H1 and H2 pass, and H5 is {{h5.verdict word}}, decided by
> {{◆deciding_controls}} (the controls the scorecard names under the row).

- *[if H5 is falsified and C6 ∈ `◆deciding_controls`]* — the B2 framing "if one-epoch parity"
  applies (`branch-map-v2.md` B2).
- *[else]* — the B2 framing "otherwise" applies: the value of |U| beyond {{◆deciding_controls}}
  is not established, and no one-epoch wording is used. (Resolved by ruling B3.) The scorecard's
  printed row label, "(1-epoch diagnostic ties μ)", is not copied into the paper in this case.

**T-TR-5 · row 5.**
> Tree row 5 holds: the confirmatory pair did not both pass (H1 {{h1.verdict word}}, H2
> {{h2.verdict word}}), so the result is reported as mixed (prereg §10.6).

- *[if H1 = pass and H5 ≠ pass]* — append "H5 is {{h5.verdict word}}, decided by
  {{◆deciding_controls}}." (Resolved, C3: the research question's "H1 holds, H5 fails" case is B6
  "if H1 passed and H2 did not"; "one-epoch ties" is said only if control C6 falsified H5.)

**T-TR-6 · row 6.**
> Tree row 6 holds: the grid is interaction-dominated (H3, §5.5).

**The abstract's confirmatory sentence.** The pre-registration requires that both results be
stated pass or fail in the abstract, whatever they are (pr:1933-1934; 04 §7.7), and that a
positive result be claimed only when both pass (pr:1943-1944). The abstract draft's shared
confirmatory sentence (`abstract.md`) is the filled form of these templates.
- **T-AB-1** [H1 = pass and H2 = pass]: "Both confirmatory hypotheses pass: the unstable-mode
  count |U| ranks the benefit within domains (H1), and the unstable fraction f predicts its sign
  (H2)."
- **T-AB-2** [otherwise]: "Of the two confirmatory hypotheses, H1 {{h1.verdict word}} and H2
  {{h2.verdict word}}. By the pre-registration a positive result is claimed only when both pass,
  so the result is reported as mixed."

**Verdict words** (fixed): pass → "passes"; falsified → "is falsified"; not_supported → "is not
supported"; underpowered → "is underpowered"; not_estimable → "is not estimable"; scoping_null →
"returns a theory-scoping null"; mechanism_null → "returns a mechanism-level null".

---

