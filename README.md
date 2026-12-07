# JEPA-RESEARCH

Original research on JEPA (Joint-Embedding Predictive Architecture) world models, conducted
entirely on a single consumer laptop (RTX 3050, 4 GB VRAM).

**Outcome.** A pre-registered test of whether the stability ratio μ from Drive-vs-Decay
(arXiv:2610.02344), computed before any training, predicts where JEPA pretraining beats training
from scratch. It did not: H1, H3 and H5 were falsified, H2 was underpowered, H4 was a scoping null,
and the CIFAR-100 anchor check did not pass. Verdicts: `results/scorecard.md`. Every decision:
`results/gate-ledger.md`. The paper draft in `docs/paper/` was not submitted. A 5-page version is
in `docs/paper/short/`.

Pipeline: multi-agent literature survey → gap analysis → research question selection →
hypotheses & experiment design → architecture specs → implementation → experiments → paper.

- Research notes: `research/`
- Implementable specs: `docs/`
- Constraints every decision honors: `research/constraints.md`

## AI disclosure

AI was used in this project.
