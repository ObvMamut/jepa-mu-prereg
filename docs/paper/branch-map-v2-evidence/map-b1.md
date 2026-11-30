
### 1.1 The dimension fact (P0, established 2026-11-30, before any result)

`exploratory-plan.md` §3 computed this from the filed `predictions-v1.csv`.

- **Within every domain, |U| and the mode dimension `n_modes` = n_data · n_pred order no pair of
  cells oppositely.** The discordant pairs are 0 of 36 in time series, 0 of 15 in audio and 0 of
  36 in tabular. |U| differs from `n_modes` only by breaking `n_modes`'s ties.
- **So exploratory analysis E1 cannot reach its margin.** E1 is the comparison Δρ_E1 =
  ρ_pooled(|U|) − |ρ_pooled(n_modes)|, scored with H5's rules. On the complete grid, every benefit
  outcome without exact ties in d gives Δρ̂_E1 ≤ 0.096, below the 0.10 margin. The bound rises
  to 0.107 with exact ties in d, and to 0.172 if time series loses weight.
- **No framing may claim or imply that |U| shows stability content beyond dimension** (the
  coordinator's ruling, 2026-11-30). Every positive statement about H1 reads: "μ's count, which at
  our initialisation orders cells as their mode dimension does, ranks benefit". An H5 pass
  against controls C4 and C5 does not change this (r2 W1).
- **f is different, hedged.** f = |U| / n_modes divides the dimension out, so H2's statistic is
  the one that is not a dimension proxy by construction. The paper may say so, hedged: that f's
  ordering carries stability content is not shown either.
- **Uncertainty (exploratory analysis E3).** The filed SD of |U| covers the 64 predictor draws
  only. One alternate data-side draw moved |U| by a median of about 4.5 filed SDs, and up to about
  27. Yet no H1 ordering and no H2 class changed, because the gaps between cells are set by
  `n_modes`. This is mentioned only where uncertainty is discussed (the results template's H1 and
  H2 notes, and the discussion's limitations).
