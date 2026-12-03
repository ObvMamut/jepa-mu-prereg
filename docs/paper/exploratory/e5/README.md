# E5: is Arm S's compute cap too generous?

**Exploratory (pre-declared 2026-11-30); never a verdict.** The analysis is
`docs/paper/exploratory-plan.md` §6b, and the Methods wording is in
`docs/paper/drafts/methods.md`, §4.3.3. Its sentences are T-E5-1 to T-E5-3 in
`docs/paper/drafts/results-template.md`.

`e5.py` was written and tested on **2026-12-03**, before any final result existed. Its tests
(`tests/exploratory/test_e5.py`) use synthetic fixtures only: logs written in tmp dirs by the real
trainer on the CPU. No real `runs/` log and no file of `results/` was read or run on.

## What it does

Arm P times its host-side mask draw inside the GPU-seconds bracket, so `cap_S` is too generous to
Arm S by the draw's share `f_cell` of Arm P's step (gap N3). Only Arm S's stop test reads `cap_S`.
A smaller cap can only stop the same trajectory earlier, so E5 replays each Arm S run's own
`train_log.csv` with `cap_S × (1 − f_cell)`. That makes it exact, with no GPU and no re-run.

- **Runs:** every Arm S run, the 5 finals and the LR-sweep points of every cell.
- **The rule replayed:** the trainer's own, decision for decision:
  - the A15 plateau rule with its warm-up floor;
  - the compute cap at the nearest boundary, or a sweep's truncation at `cap / 4`;
  - the hard ceiling;
  - divergence.

  The pure pieces come from `jepa_mu.train.stopping` and `jepa_mu.train.optim`.
- **Two readings of `f_cell`:** the `median` row's `share_of_P_step_pct / 100`, from
  `docs/paper/exploratory/w1/`:
  - **E5-P**, from `bench_fractions_pcore.csv`: the realistic reading;
  - **E5-E**, from `bench_fractions_ecore.csv`: the upper bound.
- **A built-in check:** at the recorded cap (`f_cell = 0`), the replay must reproduce every run's
  recorded stop and primary checkpoint. If any run fails, the script writes nothing and exits 3.

For each cell that changes, the script reports one basis:

- **`kept`:** only stop epochs move. The earlier checkpoint is `primary.pt`, so Δ is the primary Δ.
- **`proxy`:** some final's primary moves. Checkpoint GC did not keep that checkpoint, so the script
  reports the mean val top-1 of the cell's Arm S finals, from the logs. A proxy is not a Δ.
- **`sweep_only`:** only sweep truncations move. Nothing can be formed, because a sweep logs its
  val count only where it stopped.

## Run it (once, after P6)

```sh
uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e5/e5.py \
    --root <repo-root> --out <dir>
```

## Reads (under `--root`, read-only)

- `configs/runs/p{2-5}-*-sup-s*.yaml` and `configs/derived/{run_id}.json`, through
  `runner.sweep.read_frozen_config`.
- `results/cell_budgets.csv`, for `cap_S`. Each run's derived cap must equal it.
- `docs/paper/exploratory/w1/bench_fractions_{pcore,ecore}.csv`.
- `runs/{run_id}/train_log.csv` and `runs/{run_id}/train_summary.json` of every Arm S run.
- `results/benefit.csv` (column `delta`). The final scorecard writes it, and the script reads it
  only if some cell is affected.

## Writes (into `--out`)

- `e5_runs.csv`: one row per reading and run. It gives the recorded and counterfactual stops
  and primaries, what changed, and the logged val top-1 at each.
- `e5_summary.json`: canonical JSON. It holds:
  - the counts per reading and domain;
  - the affected cells, each with its basis, Δ or proxy;
  - the template to fill (T-E5-1, or T-E5-2 and its clauses);
  - the sha256 of every input.
- `digest.txt`: the sha256 of both files. The fill record (`results-template.md` §11) cites it.

Exit codes:

- 0: done.
- 2: a usage error, or a required input is missing.
- 3: an input is inconsistent.

On exit 2 or 3, nothing is written.
