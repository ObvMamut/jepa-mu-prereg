# Phase-3 digest brief (shared by digests A–D)

## The project in one paragraph

This is a pre-registered JEPA research study (arXiv cs.LG) on one laptop: an RTX 3050 with 4 GB VRAM, and a 300 GPU-hour budget.

- **Gate 1 (μ predictions frozen) is done.** The commit is 8051120, tagged `prereg-v1`.
- **Phase 2 is merged on `main`** (79adaa8): the training stack, the run entry point, the queue, P1 and the G2 verdict, verified on the CPU only.
- **The GPU waits** on the user's review, `docs/superpowers/phase2-user-review.md`.
- **Phase 3 builds, on the CPU only, everything P2–P7 and gates G3/G4 need.** The list is in `docs/superpowers/phase3-prep/README.md`.

Your digest is the input from which the controller writes the Phase-3 implementation plan. The plan's implementers will see only their task, so the digest must carry every exact value, with its source line.

## Authority (binding)

- **What outranks what.** `research/*` and the frozen `prereg/preregistration.md` outrank `docs/architecture/0x`. Within 0x, 01–04 win on science and 06 wins on lifecycle (`docs/00-PROJECT.md` §6).
- **The prereg is frozen.** Where it and 0x differ, code follows the prereg text, and the difference goes in your §3.
- **Phase-2 rulings bind.** They are the plan's "R" rulings in `docs/superpowers/plans/2026-11-19-phase2-train-stack.md`; the "Ruling" lines of `docs/superpowers/ledgers/2026-11-19-phase2-train-stack.md`; `docs/architecture/99-redteam-report.md` §6–§7; and the pre-Phase-2 closure register `docs/superpowers/phase2-prep/closure-register.md`.
- **Reuse the Phase-2 digests; don't redo them.** They are `docs/superpowers/phase2-prep/digests/*.md` and the audits beside them, and they already cover much of the Phase-3 scope. Re-verify their claims against the merged code and the current docs, and say where they are stale.
- **The merged code is the interface.** Read the modules you build on, and give exact signatures with file:line references.
- **The frozen set is untouchable.** That means `src/jepa_mu/mu/**`, `data/tokenizers.py`, `data/masks.py`, `configs/mu/**`, `configs/backbones/**` and everything `jepa_mu.mu.verify.frozen_paths()` lists. Phase-3 code may not live in it or be imported by it, and must never import `jepa_mu.mu.predict` (06 §4).

## Output: your digest file, with these sections in this order

0. **Headline findings, bad news first** (≤ 10 bullets).
1. **Requirements.** Numbered, each with its exact values copied verbatim and a `file:line` source.
2. **Existing code to build on.** Exact signatures (`file:line`), and what must change in each.
3. **Conflicts between sources.** Each with its resolution under the hierarchy above.
4. **Gaps needing a ruling.**
   - Each gap gets an ID G-n and gives: the question, the options, a recommended ruling, why, and the cost if wrong.
   - Tag each gap:
     - `[frozen-reading → user]` when it interprets a frozen prereg sentence. The user reviews these, like prereg §16.4.
     - `[engineering]` otherwise.
   - Recommend; don't ask. The controller rules.
5. **Proposed file map and task breakdown.**
   - A task is one reviewable unit with its own tests: files, interfaces produced and consumed, and dependencies on other tasks.
   - Put cross-digest interfaces in a separate list at the end. These are things your area needs from another digest's area, or provides to it.
6. **Test cases with exact expected values.** Where possible, compute them on the CPU in your scratch directory and say how. Synthetic data only.
7. **Compute.**
   - The GPU cost of building Phase 3 must be 0. Any GPU cost the built code will later imply for P2–P7 goes against the 300 GPU-h budget, with estimated VRAM and wall-clock.
   - Also give the CPU cost of the analysis.

**Appendix: what you read**, with line ranges, and what you did not read.

Target length is ≤ 600 lines. Be dense and exact, and explain why where a reader would otherwise guess. The user is learning.

## Rules

- **Read-only, apart from your own digest file** at the path in your dispatch.
  - No git operations.
  - No edits to any other file.
  - No subagents.
- **No GPU.**
  - Set `CUDA_VISIBLE_DEVICES=` for any Python you run.
  - Never run `nvidia-smi`, the smoke, the queue, `env_baseline --record` or any training on real data.
- **Python and scratch.**
  - Python only via `uv run --frozen --offline --no-sync python -I …` from the repo root.
  - Scratch files go under `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/phase3-prep/<your letter>/`.
  - /tmp is a 16 GB tmpfs; keep scratch under 1 GB.
- **No new citations.** An arXiv ID may appear only if it already appears in `research/` or the docs. No network.
- **Reply ≤ 8 lines:** status, the digest path, its line count, your top 3 findings, and the number of gaps tagged `frozen-reading`.
