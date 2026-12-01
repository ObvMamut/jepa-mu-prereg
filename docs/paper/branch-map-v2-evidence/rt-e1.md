**Exploratory analysis E1: |U| against the mode dimension (`exploratory-plan.md` §3).** The
reading rule is V4's, copied here so that the sentence is fixed before the data. The fields are
those of E1's script, which prints Δρ̂_E1, its one-sided 90% lower bound and ρ_pooled(n_modes)
with its 95% CI; they are not in `scorecard.md`.
- **T-E1-1** [Δρ̂_E1 ≥ 0.10 and lower bound > 0]: "Exploratory analysis E1: Δρ̂_E1 =
  {{e1.delta}}, one-sided 90% lower bound {{e1.bound}}. On this grid the filed count ranked
  benefit beyond what n_data · n_pred explains. On the complete grid this was reachable only with
  exact ties in d ({{e1.tie_note}}). It is exploratory, is never promoted and changes no verdict."
- **T-E1-2** [lower bound ≤ 0]: "Exploratory analysis E1: Δρ̂_E1 = {{e1.delta}}, one-sided 90%
  lower bound {{e1.bound}}. The count's ranking of benefit is not separable from the dimension
  product, so any H1 or H5 success is equally explained by dimension."
- **T-E1-3** [otherwise, defined]: "Exploratory analysis E1: Δρ̂_E1 = {{e1.delta}}, one-sided 90%
  lower bound {{e1.bound}}. The count is not separated from the dimension product, which gives no
  support for content beyond dimension. This is not a partial pass."
- **T-E1-4** [no defined domain]: "Exploratory analysis E1 is undefined: {{e1.reason}}."
- Mandatory with each: "ρ_pooled(n_modes) = {{e1.rho_modes}} (95% CI [{{e1.ci.lo}},
  {{e1.ci.hi}}]). Before any result, the filed predictions fixed that on the complete grid, without
  exact ties in d, Δρ̂_E1 cannot exceed 0.096 (`exploratory-plan.md` §3)."

