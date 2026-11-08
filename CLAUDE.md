# JEPA-RESEARCH

Original research project on JEPA (Joint-Embedding Predictive Architecture) world models,
targeting an arXiv (cs.LG) paper. All experiments run on one laptop: RTX 3050, 4 GB VRAM.

## Read these first

1. `research/constraints.md` — hardware feasibility rubric. **Binding on every decision.**
2. `docs/00-PROJECT.md` — current project state, roadmap, and how to resume work.
3. `research/question/research-question.md` — the question and hypotheses (once written).

## Repository layout

- `research/literature/` — fleet-produced literature survey (00-landscape.md is the map)
- `research/gaps/` — gap analysis
- `research/question/` — candidates, decision memo, chosen question, experiment design
- `docs/architecture/` — implementable specs for model, training, data, eval, experiments, engineering
- `docs/paper/` — paper outline and, later, the paper itself
- `src/`, `configs/`, `runs/` — created when coding starts (see docs/architecture/06-engineering.md)

## Conventions (binding)

- **Citations**: every arXiv ID or DOI cited in any file must have been verified by fetching
  it (arXiv Atom API / DOI resolve). Never cite from memory.
- **Compute claims**: any proposed run states estimated VRAM, wall-clock hours, and totals
  against the 300 GPU-hour budget in `research/constraints.md`.
- **No paid/metered APIs, no new credentials, no cloud.** Free endpoints and local tools only.
- **Docs style**: markdown + mermaid, written as full implementable specs *with explanations* —
  the user is learning; explain the why, not just the what.
- **Python env**: `uv` with the project venv (`.venv`); never the system Python.
- **Git**: commits under the user's identity only; no Claude attribution of any kind.
- Training code must checkpoint and resume cleanly — runs last days on a machine that may sleep or crash.
