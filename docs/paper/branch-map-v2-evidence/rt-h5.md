## 7. §5.6 H5 — the count against the trivial controls — Figure F7

**Decision order in code** (robustness.py:440-445). The two decisive comparisons are
`_falsifies` (bound ≤ 0) and `_clears` (Δρ̂ ≥ 0.10 and bound > 0) (robustness.py:296-304).

1. some control's `bound` ≤ 0 → `falsified`;
2. every control clears → `pass`;
3. otherwise → `not_supported`.

An undefined (NaN) comparison meets neither, so it can only end in `not_supported`, or in
`falsified` through another control (prereg pr:1173-1183). The states are
`Verdict = Literal["pass", "falsified", "not_supported"]` (robustness.py:153). H5 compares |U|,
the statistic the code calls `mu` (`unstable_count`), with each control.

**Control names** (fixed; printed "control C1" … "control C6" in every sentence, §0.3): C1
dataset size (log₁₀ n_train); C2 spectral-decay slope; C3 intrinsic dimension (the MST log-log
slope m); C4 data-side-only μ; C5 predictor-side-only μ; C6 one-epoch RankMe slope.

**T-H5-c · one sentence per control (mandatory, C1 to C6).** State words: `bound` ≤ 0 → "|U| is
not shown to beat it"; clears → "cleared"; neither, with defined numbers → "not cleared
(margin)"; `delta_rho` or `bound` `undefined` → "undefined (no domain defined)".
> {{name}} (control {{Ck}}): Δρ̂ = {{h5.delta_rho[Ck]}}, one-sided 90% lower bound
> {{h5.bound[Ck]}}; {{state word}}.

**T-H5-1 · falsified.**
> H5 is falsified: against {{◆deciding_controls}}, the paired-bootstrap one-sided 90% lower bound
> of Δρ = ρ_pooled(|U|) − |ρ_pooled(control)| is at or below 0, so |U| is not shown to beat
> {{it|them}} (Figure F7).

- *[if C6 ∈ `◆deciding_controls`]* — "|U| and the one-epoch diagnostic (control C6) tie: |U| is not
  shown to beat it. By the pre-registration, this one-epoch parity removes the 'before any
  training' headline, and the paper leads with the mediator chain and theory scoping (prereg §5
  H5)."
- *[if C6 ∉ `◆deciding_controls`]* — "The one-epoch diagnostic (control C6) is not among them, so
  this is not the one-epoch parity the pre-registration names. |U|'s value beyond
  {{◆deciding_controls}} is not established." (Resolved by ruling B3; `branch-map-v2.md` B2.)

**T-H5-2 · pass.**
> H5 passes: against every control, the pooled within-domain rank correlation of |U| is ahead by
> at least 0.10, with a one-sided 90% lower bound above 0 (Figure F7).

- **Mandatory caveat** (r2 W1, ruling): "A product of the two dimension counts could beat each one
  alone, so an H5 pass against controls C4 and C5 does not separate stability from dimension.
  Within every domain |U| orders no pair of cells oppositely to their mode dimension (§5.2), and
  exploratory analysis E1 compares |U| with that product directly (§5.7)."

**T-H5-3 · not_supported.**
> H5 is not supported: no control's lower bound is at or below 0, but |U| does not clear
> {{◆deciding_controls}} by the pre-registered margin, or that comparison is undefined
> (Figure F7).

- *[if C6 ∈ `◆deciding_controls`]* — "|U| is ahead of the one-epoch diagnostic (control C6), with a
  lower bound above 0, but by less than the margin. That is not the parity the pre-registration
  names, so the 'before any training' headline is not withdrawn on this ground." (Resolved by
  ruling B3; `branch-map-v2.md` B2, open question 2.)

**Clauses for every H5 state:**
- **C-H5-a** [`h5.dropped[C4]` contains audio; expected to fire]: "Control C4 is 1,024 in every
  audio cell, so its Spearman there is undefined. The audio domain is dropped from both sides of
  the comparison of |U| with control C4, which becomes (9 ρ_TS + 9 ρ_TAB)/18 (prereg §8)." For any
  other non-empty `h5.dropped[Ck]`: "For control {{Ck}}, {{h5.dropped[Ck]}} is dropped from both
  sides of the comparison."
- **C-H5-b** (mandatory): "Controls C1–C4 are dataset-level, so they tie across a dataset's three
  backbones and are limited by ties within a domain by construction. Control C5 is the comparison
  on μ's predictor-side axis."
- **C-H5-c** [C4 or C5 ∈ `◆deciding_controls`]: "Within a domain, the ranking of |U| is already
  close to the product of controls C4 and C5 (ρ(count, C4 × C5) = 1.000, 0.956 and 1.000 at P0;
  prereg §8). The pre-registration names this as the likely reason for failing against either."
- **C-H5-d** [`h5.discarded_replicates[Ck]` > 0]: "{{n}} of 10,000 replicates had no defined
  domain for control {{Ck}} and were discarded."
- **C-H5-e** [`h5.mc_fragile[Ck]` = yes]: "The lower bound for control {{Ck}} is
  Monte-Carlo-fragile (band [{{h5.band[Ck].lo}}, {{h5.band[Ck].hi}}] straddles 0). The verdict
  stands as computed (RD-B2)."
- **C-H5-f** (mandatory): "H5 is secondary (04 §7.7)."

---

