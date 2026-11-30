## 2. Abstract draft (hedged for unknown outcomes)

Placeholders in `[brackets]`; framing-dependent sentences marked ⟨B#⟩ (the framings of §4).
Target ≤ 200 words. The full per-framing text is `drafts/abstract.md`.

> Joint-embedding predictive architectures (JEPAs) are transplanted into new domains at a
> rate of hundreds of papers per year, yet a 2026 wave of studies finds JEPA's benefit
> unstable across backbones (time series, arXiv:2609.31680) and below that of other
> pretraining objectives (tabular, arXiv:2609.25541; EHR, arXiv:2610.29528), with no
> settled account of domain fit. Separately, Drive-vs-Decay (arXiv:2610.02344) derives a
> quantitative theory of early JEPA training dynamics: a CPU-computable stability ratio
> μ = γ/σ governing early collapse. We pre-registered the bridge: μ, with its full pipeline
> frozen and timestamped before any GPU run, predicting the within-domain rank (by the
> unstable-mode count |U|) and sign (by the unstable fraction f) of JEPA's benefit over
> training from scratch across a 3-backbone × 8-dataset grid (time series, audio, tabular;
> matched compute, plateau stopping, equal tuning, frozen-probe endpoint; [N] runs, [T]
> GPU-hours on one 4 GB consumer GPU). Confirmatory results: H1 (rank) [passed / was not
> supported / was falsified]; H2 (sign) [passed / was not supported / was falsified / was
> declared underpowered]. ⟨B1⟩ |U| also beat six pre-registered controls by the
> pre-registered margin. / ⟨B2⟩ |U| did not beat [controls] by the pre-registered margin,
> so its value beyond them is not established. / ⟨B6⟩ The results are mixed: [one
> sentence]. ⟨chain⟩ [One sentence: where the mediator chain held, and where it failed or
> stayed open.] In every case we release, to our knowledge, the first cross-domain
> controlled pretrain-vs-scratch benefit grid with pre-registered predictions, and a
> per-link verdict on whether Drive-vs-Decay's theory transports.

Why hedged this way:

- **True under every framing.** The two fixed opening sentences (the gap; the design) hold under
  every framing.
- **The confirmatory sentence is fixed too.** It states H1 and H2 pass or fail in every framing, as
  the prereg requires: "both results are stated pass or fail in the abstract" (pr:1933-1934; r2 F1).
- **Positive only if both pass.** The positive framing is conditional on both confirmatory
  hypotheses passing (pr:1943). Otherwise the results sentence says "mixed", and secondaries come
  after.
- **The two statistics are named apart** (|U| for rank, f for sign; r2 W2).
- **The comparator is scoped (r2 O1).** "Over training from scratch" is attached only to this
  paper's target. The cited wave compares JEPA with other objectives as often as with scratch.
- **The deliverable sentence holds under every framing.** It states the unconditional deliverable,
  which is what makes the paper citable even on the worst framing (`research-question.md` §5). Its
  priority claim carries "to our knowledge" (r2 X2).
