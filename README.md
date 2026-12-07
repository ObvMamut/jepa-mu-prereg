# Does a stability ratio predict when JEPA pretraining helps?

A pre-registered test of whether the stability ratio μ from
[Drive-vs-Decay](https://arxiv.org/abs/2610.02344) can say in advance where JEPA pretraining beats
training from scratch. μ is computed on a CPU, before any training.

**Short answer: in this study, it could not.** Both confirmatory hypotheses failed to pass: H1 was
falsified and H2 was underpowered. So the result is mixed, not a positive finding.

- **The paper:** a 5-page write-up is in [`docs/paper/short/`](docs/paper/short/main.tex). It was
  not submitted anywhere.
- **Status:** finished, December 2026.
- **Hardware:** one laptop with an RTX 3050 GPU (4 GB). The study used 77.4 of the 300 GPU-hours it
  budgeted.

## The idea in plain words

**The problem.** A JEPA (joint-embedding predictive architecture) learns by hiding part of an input
and predicting the hidden part's *representation* from the visible rest. Pretraining a model this
way sometimes helps a lot and sometimes hurts. Usually the only way to find out is to train it both
ways and compare.

**The theory.** Drive-vs-Decay proposes a theory of early collapse in JEPA training. Each mode of
the data has a *drive*, from the structure the mask leaves predictable, and a *decay* toward a
collapsed, constant solution. The theory proposes that a mode escapes collapse when the ratio
μ = drive / decay exceeds 1. μ needs no training: it is computed from the data and the predictor's
initialisation.

**The bet.** Suppose the dataset–backbone pairs with more unstable modes (|U|, the number of modes
with μ > 1) are the ones where pretraining pays off. Then μ would work as a cheap pre-flight gauge.

**The test.** We wrote down every prediction and threshold and timestamped them on GitHub before
any GPU run. Then we trained 24 backbone × dataset combinations to check them.

```mermaid
flowchart LR
    A["8 datasets × 3 backbones<br/>(time series, audio, tabular)"] --> B["μ and |U| on CPU<br/>at initialisation"]
    B --> C["Freeze: predictions, thresholds,<br/>analysis rules → hashed, tagged, pushed<br/>(prereg-v1, 2026-11-18)"]
    C --> D["Arm P: JEPA pretraining, 3 seeds<br/>Arm S: from scratch, 5 seeds"]
    D --> E["Same frozen linear probe on both<br/>benefit d = P − S"]
    E --> F["Scorecard, run once<br/>(2026-12-03)"]
```

## Results

Every verdict below comes from [`results/scorecard.md`](results/scorecard.md), which the analysis
code generates and nobody edits by hand.

| Test | Role | Prediction | Verdict | Deciding numbers |
|---|---|---|---|---|
| H1 | confirmatory | \|U\| ranks the benefit within each domain | **falsified** | ρ_pooled 0.2089, 95% CI [−0.0107, 0.6233]; the lower bound is ≤ 0 |
| H2 | confirmatory | The cells with an above-median unstable fraction are the ones that benefit | **underpowered** | 19 of 24 cells sign-resolvable (12 needed). In each domain, those cells share one sign, so 0 domains could be scored (2 needed) |
| H3 | secondary | The benefit splits into a backbone effect plus a dataset effect | **falsified** | Interaction share 0.7797, CI [0.3265, 1.0000] |
| H4 | secondary | \|U\| → early collapse → benefit | **scoping null** | Link 1, whether \|U\| ranks early rank growth, failed in all three domains |
| H5 | secondary | \|U\| beats six trivial controls | **falsified** | Against C5, the predictor half of μ alone: Δρ̂ −0.0567, one-sided 90% bound −0.2188 |
| Anchor OK | qualifier | Both CIFAR-100 anchor cells show early rank growth, which would make an implementation fault less likely | **no** | b1 early-rank-slope CI [−0.9907, 0.0264] includes 0 |

### The benefit grid

This is the effect size *d* for each cell: JEPA's linear-probe test accuracy minus scratch's, in
units of the cell's seed noise. **Bold** marks a sign-resolvable cell, one whose 95% interval for
the raw benefit excludes 0.

| Domain | Dataset | b1 (Transformer) | b2 (ConvNet) | b3 (MLP-Mixer) |
|---|---|---:|---:|---:|
| Time series | ElectricDevices | **−13.23** | −2.41 | −1.21 |
| | FordA | **−14.84** | −2.36 | +2.71 |
| | PenDigits | **−4.53** | **−7.45** | **−4.86** |
| Audio | AudioMNIST | **−22.80** | **−5.26** | **−25.45** |
| | SpeechCommands | **−8.14** | **−31.01** | **−52.67** |
| Tabular | Adult | **−3.82** | **−4.88** | −0.22 |
| | Helena | **−15.29** | **−23.91** | **−3.25** |
| | Jannis | **−21.76** | **−52.76** | **−8.26** |

At the pre-registered checkpoints, the benefit was negative in 23 of 24 cells, including all 19
sign-resolvable ones. Read that alongside where each arm's checkpoint fell:

- **JEPA (Arm P):** each run's checkpoint is the epoch with the lowest validation JEPA loss. It fell
  inside or at the end of the learning-rate warm-up in 45 of 72 runs.
- **Scratch (Arm S):** each run's checkpoint is the epoch with the best validation accuracy. It fell
  inside or at the end of the warm-up in 22 of 120 runs.
- **Fixed horizon:** one JEPA seed per cell was also trained to its epoch cap. There, the benefit
  was negative in 19 cells and positive in 5.

No pre-registered analysis separates the checkpoint rule from the training objective, so this study
gives the negative sign no cause.

Which backbone does best depends on the dataset: interactions carried most of the variance (H3).

### What this says about Drive-vs-Decay, and what it does not

- **It does not disprove the theory.** The anchor check failed, so three readings stay open, and
  the design cannot tell them apart:
  - μ at initialisation is the wrong instrument;
  - the theory does not transport to these data types;
  - our implementation has a fault.
- **We used μ outside its home regime.**
  - The source paper validates its initialisation-time relation on tabular data only. For images,
    it measures after the predictor has equilibrated.
  - We used μ at initialisation, mostly on time series and audio.
  - We used it to predict an outcome it was never validated against: the downstream probe benefit.
- **\|U\| behaves like a dimension count.**
  - Within each domain, \|U\| ranks the cells almost exactly as the number of valid mode pairs does:
    Spearman 1.000 (time series), 0.956 (audio) and 0.996 (tabular). We found this in the filed
    values before any result came in.
  - So even if H1 had passed, it could not have shown that \|U\| carries information beyond
    dimension.
  - The count is also saturated (unstable fraction ≥ 0.99) in 10 of the 24 cells.

## Check the pre-registration yourself

| Tag | Date (UTC) | What it froze |
|---|---|---|
| `prereg-v1` | 2026-11-18 | μ for all 77 candidate, reference and smoke-test cells, plus the H1–H5 thresholds, the controls and the analysis rules (124 hashed files). GitHub received it at 19:28:05Z, before any training run. |
| `prereg-v1.1` | 2026-11-20 | Amendment 1, filed before the first grid run: the grid, fixed from pilot timing alone, and two readings of the verdict rules. |
| `prereg-v1.2` | 2026-12-01 | Amendment 2, filed before the scorecard: a held-out confirmation, to run only if H1, H2 and H5 passed. It did not run. |

To check the freeze, run:

```bash
git show prereg-v1                                   # the tag message holds the manifest's sha256
git checkout prereg-v1 && sha256sum -c prereg/MANIFEST-v1.sha256
```

Every decision made after the freeze is dated in [`results/gate-ledger.md`](results/gate-ledger.md),
together with who made it.

## Reproduce

You need Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The μ pipeline and the tests run
on a CPU; only training needs an NVIDIA GPU.

```bash
uv sync --frozen                                               # the exact locked environment
make check                                                     # ruff and the test suite
uv run --frozen python -I -m jepa_mu.mu.verify --hash-only     # frozen μ code and outputs match the manifest
uv run --frozen python -m jepa_mu.data.registry fetch --all    # public datasets, ~12 GB, hash-checked
uv run --frozen python -I -m jepa_mu.mu.verify                 # bitwise re-run of every filed μ (~16 min CPU)
```

The repository includes the filed μ predictions and the per-seed results (`results/*.csv`). It does
not include the per-run logs and checkpoints under `runs/`, so the scorecard cannot be regenerated
from this repository alone.

## What's where

| Path | Contents |
|---|---|
| [`results/scorecard.md`](results/scorecard.md) | Every verdict, with the numbers that decided it |
| [`results/gate-ledger.md`](results/gate-ledger.md) | Every decision, dated, with who made it |
| `results/*.csv` | Per-run results, the benefit grid, the predictors |
| [`prereg/`](prereg/) | The pre-registration, its two amendments, the filed μ predictions, the hash manifests |
| [`src/jepa_mu/`](src/jepa_mu/) | The code: data, μ, models, training, evaluation, runner, analysis |
| [`configs/`](configs/) | Backbone recipes, the μ pipeline, arms, datasets, run configs and queues |
| [`docs/paper/short/`](docs/paper/short/) | The 5-page paper (LaTeX) |
| [`docs/paper/latex/`](docs/paper/latex/) | The full-length draft (not submitted) |
| [`docs/architecture/`](docs/architecture/) | The specs the code was built from |
| [`research/`](research/) | Literature survey, gap analysis, and how the question was chosen. [`constraints.md`](research/constraints.md) is the hardware rubric. |

To build the short paper (from `docs/paper/short/`, with a standard TeX Live), run:

```bash
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error main.tex
```

## Compute

| | |
|---|---|
| GPU | 1 × NVIDIA RTX 3050 laptop GPU, 4 GB VRAM |
| GPU-hours used | 77.366 of 300 budgeted |
| Training runs | 353, counting the pilot and the learning-rate sweeps but not the smoke tests |
| Largest peak VRAM of any run | 1.846 GiB |
| Backbones | Transformer, ConvNet and MLP-Mixer, each 4–6M parameters |

## Reference

The theory under test:

> J. L. De Melo Costa, S. W. Ahn, F. Popineau, A. Rimmel and B.-L. Doan. *Drive vs. Decay: On the
> Training Dynamics of Joint-Embedding Predictive Architectures.* arXiv:2610.02344, 2026.

## License

[MIT](LICENSE), for everything in this repository. The datasets are not included: each keeps its
own license.

## AI disclosure

AI was used in this project. The gate ledger records which decisions were made by the investigator
and which were delegated.
