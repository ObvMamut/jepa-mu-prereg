# E5: is Arm S's compute cap too generous?

**Exploratory (pre-declared 2026-11-30); never a verdict.** The analysis is
`docs/paper/exploratory-plan.md` §6b, and the Methods wording is in
`docs/paper/drafts/methods.md`, §4.3.3. Its sentences are T-E5-1 to T-E5-3 in
`docs/paper/drafts/results-template.md`. Its definitions follow the controller's rulings I1–I4 of
2026-12-03 (review fix round 1), which were also made before any result.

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
- **The readings of `f_cell`:** the `median` row's `share_of_P_step_pct / 100`.
  - **E5-P**, from `docs/paper/exploratory/w1/bench_fractions_pcore.csv`: the realistic reading.
  - **E5-E**, from `docs/paper/exploratory/w1/bench_fractions_ecore.csv`: the upper bound.
  - **G**, from `--fractions-remeasured <csv>`, only when that option is given. This is the GPU
    re-measurement that D26 allows when E5-P flags cells. The file uses the same schema, and only
    its `median` rows are read; it must have a row for every Arm S cell. Its GPU-hours come from
    the ledger, not from E5. Without the option, E5 writes no reading G and says so.
- **Built-in checks:** the script writes nothing and exits 3 if any of these fails.
  - Each run trained on the committed config and derived file: the run directory's copies are
    byte-identical to them.
  - Each run's derived cap is `cell_budgets.csv`'s cap_S.
  - At the recorded cap (`f_cell = 0`), the replay reproduces every run's recorded stop and
    primary checkpoint, and the log ends at that stop. The primary comes from the trainer's
    `stop` event.

## Definitions (rulings I1, I4)

- **Stop epoch:** `epochs_trained`. A change of stop reason alone is no change.
- A run **changes** if its stop epoch or its primary checkpoint moves.
- A run is **stop-only** if its stop epoch moves and its checkpoint does not. Such runs are
  counted and flag nothing.
- A cell is **flagged** iff the reading moves at least one Arm S primary checkpoint in it. That
  can be a final's checkpoint or an LR-sweep point's truncation weights.
- **T-E5-1** iff E5-P flags no cell; otherwise **T-E5-2**. D26's GPU re-measurement trigger is
  the same condition (`readings.P.d26_flags_cells`).

Each flagged cell gets one basis:

- **`proxy`:** some final's checkpoint moves. Checkpoint GC did not keep the earlier checkpoint,
  so the script reports Arm S's val top-1 at the checkpoint it would have selected had it stopped
  at the earlier epoch. That value is the mean over the cell's finals, from the logs (ruling I2).
  It is not a Δ.
- **`sweep_only`:** only LR-sweep truncations move. No value can be formed, because a sweep
  validates only where it stops.

E5 reads no Δ. A final whose checkpoint did not move keeps `primary.pt`, so Δ with it is the
primary Δ.

## Run it (once, after P6; it does not need the final scorecard)

```sh
uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e5/e5.py \
    --root <repo-root> --out <dir> [--fractions-remeasured <csv>]
```

`--out` may not be `--root`. It also may not lie in `--root`'s `results/`, `runs/`, `configs/`
or W1 directory.

## Reads (under `--root`)

- `configs/runs/p{2-5}-*-sup-s*.yaml` and `configs/derived/{run_id}.json`, through
  `runner.sweep.read_frozen_config`. That function also reads `configs/backbones/{bb}.yaml`, and
  `results/cells.csv` if it exists.
- `results/cell_budgets.csv`, for `cap_S`.
- `docs/paper/exploratory/w1/bench_fractions_{pcore,ecore}.csv`.
- Per Arm S run, from `runs/{run_id}/`: `train_log.csv`, `train_summary.json`, `events.jsonl`,
  `config.yaml` and `derived.json`.

The one write under `--root` is `results/cell_budgets.csv.lock`. `cell_cap_s` takes a shared
lock, which creates that file if it is absent.

## Writes (into `--out`)

- `e5_runs.csv`: one row per reading and run. It gives the recorded and counterfactual stops and
  primaries, what changed, and the logged val top-1 at each.
- `e5_summary.json`: canonical JSON. It holds:
  - the counts per reading and domain;
  - the flagged cells, each with its basis and its proxy;
  - `template_fields`, which gives the value of each T-E5 field by its exact name;
  - the sha256 of every input file.
- `digest.txt`: the sha256 of both files. **The output digest for the fill record
  (`results-template.md` §11) is the sha256 of `digest.txt`**, printed on stdout as
  `digest.txt sha256 …`.

Exit codes:

- 0: done.
- 2: a usage error (including a refused `--out`), or a required input is missing.
- 3: an input is inconsistent.

On exit 2 or 3, nothing is written.
