# K-report: verified bibliography (docs/paper/references.bib)

Status: DONE. Output: `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/references.bib` (106 entries, all `@misc`).

## Counts
- arXiv IDs found: **106** (union of HEAD snapshot and working tree of `docs/paper/outline.md` and `docs/paper/drafts/*.md`, excluding `drafts/reports/`). The HEAD set and the working-tree set were identical, both when I began and when I re-read them at the end (no new IDs, no changed files).
- DOIs found: **0** (pattern `10.\d{4,9}/...` matches nothing in the in-scope files).
- Verified (returned by the arXiv Atom API, fetched 2026-11-30, 3 batches of 40/40/26 with 4 s spacing): **106**.
- Failed (not returned by the API): **0**. No API entry had an "Error" title.
- Key source: 43 from `research/literature/bibliography.bib` (matched by eprint), 18 from keys the drafts already use (no bib entry yet), 45 generated as `<firstauthor><year><firstsignificantword>` (the review-r1 IDs marked with a dagger, and the addendum IDs without a key).
- No venue exists in `research/literature/bibliography.bib` for any ID (all 82 entries there are `@misc`), so no `@article` or `@inproceedings` was written.
- For the 43 IDs already in `research/literature/bibliography.bib`, the fetched title, author list and year all agree with the existing entry (ASCII-normalised comparison). Nothing differed.
- No fetched ID has a draft-cited version that differs from the latest version. Every `vN` suffix the drafts use is the latest version.

## Key conflicts (existing key's author or year versus fetched metadata)
**0 real conflicts.**
- Checked: all 61 existing keys (43 bib, 18 draft-only), against the first author's surname and the v1 year.
- Two heuristic hits were false positives. `introduction.md` puts `fei2023jepa` and `ennadir2025joint` on one line with both IDs. Resolved by metadata:
  - 2311.15830 is `fei2023jepa`: first author Zhengcong Fei, 2023, A-JEPA.
  - 2509.25449 is `ennadir2025joint`: first author Sofiane Ennadir, 2025.
- Compound surnames: all keys agree (`alvarezcasado2026phenomenon`, `garridomunoz2026handwritten`, `ergun2026masked`).
- Every backticked key in the in-scope drafts (excluding commit hashes) exists in `references.bib`. No key was renamed.
- Generated key with a particle: `vanmiltenburg2021preregistering` (2103.06944, Emiel van Miltenburg). The surname particle is kept in the key. Say if you prefer `miltenburg2021...`.

## Description mismatches (fetched title versus how the drafts describe it)
**None clearly differ.** Every ID's description was compared with its fetched title: the review-r1 §1 table titles match exactly, the addendum table titles match exactly, and the prose descriptions in related-work, introduction, methods, appendix and threats agree.
Soft notes, not mismatches:
- 2609.35473 (`garridomunoz2026handwritten`, "Handwritten Text Recognition Lives in the High-Pixel Variance Subspace"). The introduction cites it for "accounts of domain fit ... confined to one application area, mostly choosing between SSL objectives". The abstract does compare six SSL methods across three families (pixel MIM, JEPA, contrastive) on handwriting only, so the description holds, but the title alone does not signal it. The drafts already say "cited from the fetched abstract only".
- 2611.05577 (`modgil2026readable`): the introduction cites it as a "small JEPA study" with pre-registration. The abstract's Study 1 is JEPA, but Studies 2 and 3 are autoencoders and "dials". The description is right for the headline test only.
- 2607.06639 (`khanh2026grok`): the fetched title has a missing space ("Converged:A"). I kept it as fetched and brace-protected it.
- 2609.35288 (`demirel2026jepa`): the fetched title starts with `$λ$-JEPA`. It is written as `$\lambda$-{JEPA}` in BibTeX.
- review-r1 §1 already flags claim-fidelity issues for 1805.08974, 2610.32067, 2507.02915 and 2609.32481. These are about claims, not titles or IDs, so they are out of scope here.

## BibTeX check
Scratch directory: `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/bibcheck/` (copy of the file, an `.aux` with `\citation` for all 106 keys, style `plain`).
Output of `bibtex check`:
```
This is BibTeX, Version 0.99e (TeX Live 2026/VoidLinux)
The top-level auxiliary file: check.aux
The style file: plain.bst
Database file #1: references.bib
```
- No warnings and no error messages (`warning$ -- 0` in `check.blg`).
- 106 `\bibitem` entries in `check.bbl`, for 106 `@misc` entries and 106 cited keys.
- One earlier run reported an error because my own header comment contained the string `@misc`. I fixed that in the header (no `@` remains outside entries). The output above is from the final file.

## Notes for the controller
- Entry format: `title` (brace-protected acronyms and proper nouns, e.g. `{JEPA}`, `{ImageNet}`, `{Siamese}`), `author` (all authors, "Last, First and ..."), `year` (v1 year), `eprint`, `archivePrefix = {arXiv}`, `primaryClass`, `url`. Entries are sorted by key. UTF-8 is kept as in the existing bib.
- arXiv gives names as one string, so the surname is the last token. These were set by hand: `{Álvarez Casado}`, `{De Melo Costa}`, `{Le Lidec}`, `Le, Quoc V.`, `van der Lee` and `van Miltenburg`. Other multi-part names for non-first authors (e.g. `Lage Cañellas`, `di Giovanni Bernardo`) use the last-token rule and may need a manual look if the final style prints surnames.
- Side effect: my first `uv run` in the worktree created an empty, git-ignored `.venv/` there (it did not exist). It is ignored by `.gitignore` and untracked. I stopped using the worktree for runs and used `uv run --project <worktree>` from scratch afterwards. Delete `.venv/` if no one needs it. A stray `meta.json` that my first failed script wrote into the worktree root was removed.
- Nothing else in the worktree was created or edited except `docs/paper/references.bib`.

## Per-ID table (key, source, fetched metadata)
| arXiv ID | key | key source | first author | year (v1) | primary | latest | fetched title |
|---|---|---|---|---|---|---|---|
| 2101.08134 | `abdelfattah2021zero` | generated | Mohamed S. Abdelfattah (4 authors) | 2021 | cs.LG | v2 | Zero-Cost Proxies for Lightweight NAS |
| 1902.03545 | `achille2019task2vec` | generated | Alessandro Achille (8 authors) | 2019 | cs.LG | v1 | Task2Vec: Task Embedding for Meta-Learning |
| 2609.32928 | `alvarezcasado2026phenomenon` | draft | Constantino Álvarez Casado (7 authors) | 2026 | cs.LG | v1 | Phenomenon-Graph JEPA: Label-Efficient Representation Learning for Contactless Cardiorespiratory Sensing |
| 1905.12784 | `ansuini2019intrinsic` | generated | Alessio Ansuini (4 authors) | 2019 | cs.LG | v2 | Intrinsic dimension of data representations in deep neural networks |
| 2608.23182 | `arputharaj2026comparative` | bib | Daniel Richards Arputharaj (3 authors) | 2026 | cs.LG | v1 | A Comparative Study of Label-free Representation Quality Metrics in Deep Learning |
| 2301.08243 | `assran2023self` | bib | Mahmoud Assran (8 authors) | 2023 | cs.CV | v3 | Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture |
| 2506.09985 | `assran2025v` | generated | Mido Assran (30 authors) | 2025 | cs.AI | v1 | V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning |
| 2402.11337 | `balestriero2024learning` | draft | Randall Balestriero (2 authors) | 2024 | cs.CV | v1 | Learning by Reconstruction Produces Uninformative Features For Perception |
| 2511.08544 | `balestriero2025lejepa` | bib | Randall Balestriero (2 authors) | 2025 | cs.LG | v3 | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics |
| 2105.04906 | `bardes2021vicreg` | generated | Adrien Bardes (3 authors) | 2021 | cs.CV | v3 | VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning |
| 2404.08471 | `bardes2024revisiting` | generated | Adrien Bardes (8 authors) | 2024 | cs.CV | v1 | Revisiting Feature Prediction for Learning Visual Representations from Video |
| 2611.36759 | `barmpas2026benchmarking` | draft | Konstantinos Barmpas (7 authors) | 2026 | cs.LG | v1 | Benchmarking EEG Foundation Models for Decoding Alzheimer's Disease-Relevant Neural Dynamics |
| 2611.34830 | `baur2026all` | generated | Simon Baur (3 authors) | 2026 | cs.LG | v1 | Not all world models can doubt: how training objective and architecture shape epistemic uncertainty in JEPA and RSSM world models |
| 2104.08878 | `bell2021perspectives` | generated | Samuel J. Bell (2 authors) | 2021 | cs.LG | v2 | Perspectives on Machine Learning from Psychology's Reproducibility Crisis |
| 2303.01986 | `bordes2023democratizing` | generated | Florian Bordes (3 authors) | 2023 | cs.LG | v1 | Towards Democratizing Joint-Embedding Self-Supervised Learning |
| 2103.03098 | `bouthillier2021accounting` | bib | Xavier Bouthillier (17 authors) | 2021 | cs.LG | v1 | Accounting for Variance in Machine Learning Benchmarks |
| 2607.00958 | `chemeris2026lenepa` | bib | Alexander Chemeris (3 authors) | 2026 | cs.LG | v1 | LeNEPA: No-Augmentation Next-Latent Prediction for Time-Series Representation Learning |
| 2011.10566 | `chen2020exploring` | generated | Xinlei Chen (2 authors) | 2020 | cs.CV | v1 | Exploring Simple Siamese Representation Learning |
| 2611.04338 | `chen2026patching` | draft | Peter Chen (3 authors) | 2026 | cs.AI | v1 | Patching the Protocol: A Taxonomy of Pre-Registration Repairs in LLM-Proposer Experiments |
| 2606.06539 | `chen2026synthetic` | generated | Yucheng Chen (1 authors) | 2026 | cs.CV | v2 | Synthetic Benchmarks Overstate Forward-Forward Scaling: Real-Data Limits of Layer-Local Training |
| 2610.19375 | `cheung2026one` | bib | Joshua Cheung (2 authors) | 2026 | cs.LG | v1 | One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models |
| 2610.02344 | `costa2026drive` | bib | José Lucas De Melo Costa (5 authors) | 2026 | cs.LG | v1 | Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures |
| 2609.35288 | `demirel2026jepa` | bib | Berker Demirel (6 authors) | 2026 | cs.LG | v2 | $λ$-JEPA Spectral Anti-Collapse Regularization for Self-Supervised Learning |
| 1909.03004 | `dodge2019show` | bib | Jesse Dodge (5 authors) | 2019 | cs.LG | v1 | Show Your Work: Improved Reporting of Experimental Results |
| 2610.13237 | `drexel2026predictability` | generated | Fabian Drexel (7 authors) | 2026 | eess.IV | v1 | The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging |
| 2112.10740 | `elnouby2021large` | bib | Alaaeldin El-Nouby (6 authors) | 2021 | cs.CV | v1 | Are Large-scale Datasets Necessary for Self-Supervised Pre-training? |
| 2509.25449 | `ennadir2025joint` | bib | Sofiane Ennadir (3 authors) | 2025 | cs.LG | v1 | Joint Embeddings Go Temporal |
| 2606.13315 | `ergun2026masked` | draft | Esra Ergün (4 authors) | 2026 | cs.CV | v2 | Masked and Predictive Self-Supervised Pretraining for Brain MRI: Effects of Objective Design on Disease Detection |
| 2011.13377 | `ericsson2020well` | generated | Linus Ericsson (3 authors) | 2020 | cs.CV | v2 | How Well Do Self-Supervised Models Transfer? |
| 2311.15830 | `fei2023jepa` | bib | Zhengcong Fei (3 authors) | 2023 | cs.SD | v3 | A-JEPA: Joint-Embedding Predictive Architecture Can Listen |
| 2609.31680 | `feng2026joint` | bib | Yutong Feng (4 authors) | 2026 | cs.LG | v1 | Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? |
| 2210.02885 | `garrido2022rankme` | bib | Quentin Garrido (4 authors) | 2022 | cs.LG | v3 | RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank |
| 2609.35473 | `garridomunoz2026handwritten` | draft | Carlos Garrido-Munoz (2 authors) | 2026 | cs.CV | v2 | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace |
| 2006.07733 | `grill2020bootstrap` | generated | Jean-Bastien Grill (14 authors) | 2020 | cs.LG | v3 | Bootstrap your own latent: A new approach to self-supervised Learning |
| 2610.29528 | `gupta2026joint` | bib | Ashvin Gupta (3 authors) | 2026 | cs.LG | v1 | Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs? |
| 2004.10964 | `gururangan2020don` | generated | Suchin Gururangan (7 authors) | 2020 | cs.CL | v3 | Don't Stop Pretraining: Adapt Language Models to Domains and Tasks |
| 1811.08883 | `he2018rethinking` | generated | Kaiming He (3 authors) | 2018 | cs.CV | v1 | Rethinking ImageNet Pre-training |
| 2609.16551 | `heidari2026pretext` | bib | Moein Heidari (6 authors) | 2026 | cs.CV | v1 | Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound |
| 1709.06560 | `henderson2017deep` | generated | Peter Henderson (6 authors) | 2017 | cs.LG | v3 | Deep Reinforcement Learning that Matters |
| 2311.18807 | `hofman2023pre` | generated | Jake M. Hofman (5 authors) | 2023 | cs.LG | v1 | Pre-registration for Predictive Modeling |
| 2611.18868 | `ill2026slices` | draft | Hannes Ill (4 authors) | 2026 | cs.LG | v2 | SLICES: A Benchmark and Evaluation Framework for Self-Supervised Learning on Sparse ICU Time Series |
| 2603.22649 | `ivezic2026pretext` | generated | Vedrana Ivezić (10 authors) | 2026 | cs.CV | v1 | Pretext Matters: An Empirical Study of SSL Methods in Medical Imaging |
| 2611.22537 | `iyer2026testing` | generated | Karthik Iyer (1 authors) | 2026 | cs.LG | v2 | Testing World Models on Actions They Have Never Seen: Held-Out Plans, Forecast Accuracy and Price Rules in Retail |
| 2610.32067 | `jeon2026controlled` | bib | Mingyu Jeon (3 authors) | 2026 | cs.LG | v1 | Controlled Evaluation of EEG Foundation Models: Random Initialisation, Band-Power and Validation-Selected Probes |
| 2609.25541 | `jeon2026jepa` | bib | Mingyu Jeon (3 authors) | 2026 | cs.LG | v1 | A JEPA Recipe for Tabular Foundation Models |
| 2110.09348 | `jing2021understanding` | generated | Li Jing (4 authors) | 2021 | cs.CV | v3 | Understanding Dimensional Collapse in Contrastive Self-supervised Learning |
| 2610.35766 | `kakati2026improving` | bib | Nilotpal Kakati (1 authors) | 2026 | cs.LG | v2 | Improving Signals, Declining Encoder: A Known-Answer Test of Label-Free Monitoring in Self-Supervised Learning |
| 2610.32562 | `kakati2026shared` | bib | Nilotpal Kakati (1 authors) | 2026 | cs.LG | v1 | Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction |
| 2207.07048 | `kapoor2022leakage` | generated | Sayash Kapoor (2 authors) | 2022 | cs.LG | v1 | Leakage and the Reproducibility Crisis in ML-based Science |
| 2611.30955 | `karin2026lecellmodel` | draft | Gil Karin (3 authors) | 2026 | q-bio.GN | v1 | LeCellModel: Interpretable Density Estimation over the Gene Expression Manifold |
| 2607.06639 | `khanh2026grok` | bib | Truong Xuan Khanh (1 authors) | 2026 | cs.LG | v1 | At-Grok Is Not Converged:A Measurement-Validity Audit for Grokking Representation Metrics |
| 2605.27734 | `korchinski2026learn` | draft | Daniel J. Korchinski (3 authors) | 2026 | cs.LG | v2 | Learn from your own latents and not from tokens: A sample-complexity theory |
| 1805.08974 | `kornblith2018better` | generated | Simon Kornblith (3 authors) | 2018 | cs.CV | v3 | Do Better ImageNet Models Transfer Better? |
| 2611.24781 | `kosova2026reconstruction` | generated | Ron Kosova (2 authors) | 2026 | cs.LG | v1 | Reconstruction vs. Prediction Pre-Training of Discrete Video Representations for Continuous Control |
| 2611.20269 | `lautenschlager2026self` | generated | Thomas Lautenschlager (13 authors) | 2026 | cs.CV | v1 | Self-supervised learning for zebrafish embryo phenotype evaluation: Systematic comparison of algorithms, label-efficient classification, and transfer learning |
| 2304.03456 | `lee2023rethinking` | bib | Jae-Hun Lee (5 authors) | 2023 | cs.CV | v1 | Rethinking Evaluation Protocols of Visual Representations Learned via Self-supervised Learning |
| 2611.29876 | `lee2026weight` | draft | Jonghyun Lee (2 authors) | 2026 | cs.AI | v1 | Weight Averaging at Small Budgets Confounds Formula-Labeled Pretraining in Microstructure-Property Regression: A Pre-Specified Study with Post Hoc Rechecks |
| 2610.27364 | `levy2026predictive` | generated | Mosh Levy (3 authors) | 2026 | cs.LG | v1 | Predictive Closure: A Set-Level Characterization of JEPA's Feature Selection |
| 2209.15007 | `li2022understanding` | bib | Alexander C. Li (3 authors) | 2022 | cs.LG | v2 | Understanding Collapse in Non-Contrastive Siamese Representation Learning |
| 2407.03475 | `littwin2024jepa` | generated | Etai Littwin (7 authors) | 2024 | cs.LG | v1 | How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks |
| 1711.10337 | `lucic2017gans` | generated | Mario Lucic (5 authors) | 2017 | stat.ML | v4 | Are GANs Created Equal? A Large-Scale Study |
| 2603.19312 | `maes2026leworldmodel` | bib | Lucas Maes (5 authors) | 2026 | cs.LG | v3 | LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels |
| 2407.12210 | `marks2024closer` | bib | Markus Marks (7 authors) | 2024 | cs.CV | v2 | A Closer Look at Benchmarking Self-Supervised Pre-training with Image Classification |
| 1707.05589 | `melis2017state` | generated | Gábor Melis (3 authors) | 2017 | cs.CL | v2 | On the State of the Art of Evaluation in Neural Language Models |
| 2006.04647 | `mellor2020neural` | generated | Joseph Mellor (4 authors) | 2020 | cs.LG | v3 | Neural Architecture Search without Training |
| 2410.19560 | `mo2024connecting` | generated | Shentong Mo (2 authors) | 2024 | cs.CV | v1 | Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning |
| 2611.05577 | `modgil2026readable` | generated | Manvendra Modgil (1 authors) | 2026 | cs.LG | v1 | Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations |
| 2606.03338 | `mordacq2026idest` | bib | Julie Mordacq (3 authors) | 2026 | cs.LG | v1 | IdEst: Assessing Self-Supervised Learning Representations via Intrinsic Dimension |
| 2602.02603 | `munim2026echojepa` | generated | Alif Munim (12 authors) | 2026 | eess.IV | v4 | EchoJEPA: A Latent Predictive Foundation Model for Echocardiography |
| 2003.08505 | `musgrave2020metric` | bib | Kevin Musgrave (3 authors) | 2020 | cs.CV | v3 | A Metric Learning Reality Check |
| 2002.12462 | `nguyen2020leep` | generated | Cuong V. Nguyen (4 authors) | 2020 | cs.LG | v2 | LEEP: A New Measure to Evaluate Transferability of Learned Representations |
| 2603.16281 | `panchavati2026laya` | draft | Saarang Panchavati (5 authors) | 2026 | cs.LG | v2 | Laya: A LeJEPA Approach to EEG via Latent Prediction over Reconstruction |
| 2109.08203 | `picard2021torchmanualseed3407` | bib | David Picard (1 authors) | 2021 | cs.CV | v2 | Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision |
| 2606.11387 | `polania2026small` | bib | Felipe Chavarro Polania (1 authors) | 2026 | cs.CL | v1 | Small Experiments, Cheaper Decisions: A Case Study in Staged Promotion for Micro-Pretraining |
| 2506.10178 | `psomas2025attention` | bib | Bill Psomas (9 authors) | 2025 | cs.CV | v3 | Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency |
| 2608.20516 | `rabby2026graph` | bib | Gollam Rabby (2 authors) | 2026 | cs.LG | v1 | When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse |
| 2611.08199 | `raftery2026semg` | draft | William Raftery (2 authors) | 2026 | cs.LG | v1 | Do sEMG Foundation Models Improve Cross-Subject Generalisation? |
| 2611.18914 | `relvas2026much` | draft | Carlos Eduardo Martins Relvas (2 authors) | 2026 | cs.LG | v1 | How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences? |
| 2611.35007 | `ren2026content` | draft | Mengye Ren (5 authors) | 2026 | cs.LG | v1 | The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps |
| 2611.02489 | `rico2026cross` | bib | Jonathan Adam Rico (3 authors) | 2026 | cs.LG | v1 | Cross-Domain Joint-Embedding Pretraining For Heterogeneous Industrial Time Series |
| 2405.08679 | `riou2024investigating` | bib | Alain Riou (4 authors) | 2024 | cs.SD | v1 | Investigating Design Choices in Joint-Embedding Predictive Architectures for General Audio Representation Learning |
| 2611.22158 | `sepanj2026centroid` | generated | M. Hadi Sepanj (4 authors) | 2026 | cs.CV | v1 | Centroid Spectral Coupling: Implicit Alignment and Representation Diversity in Self-Supervised Learning |
| 2608.10145 | `singh2026evaluation` | bib | Joyjeet Singh (1 authors) | 2026 | cs.LG | v1 | The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom |
| 2611.21596 | `sun2026sadl` | draft | Junhan Sun (10 authors) | 2026 | cs.RO | v1 | SADL: On the Demand-Supply Geometry of Representation Collapse |
| 2610.17573 | `tang2026benchmarking` | bib | Jiaqi Tang (10 authors) | 2026 | cs.CV | v1 | Benchmarking Self-Supervised 3D Medical Vision Foundation Models and Transferability Estimation |
| 2602.23916 | `tang2026topology` | bib | Jiaqi Tang (6 authors) | 2026 | cs.CV | v2 | Topology-Driven Transferability Estimation of Medical Foundation Models for Segmentation |
| 2602.03604 | `terver2026lightweight` | bib | Basile Terver (11 authors) | 2026 | cs.CV | v3 | A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures |
| 2312.04000 | `thilak2023lidar` | generated | Vimal Thilak (8 authors) | 2023 | cs.LG | v1 | LiDAR: Sensing Linear Probing Performance in Joint Embedding SSL Architectures |
| 2410.05016 | `thimonier2024t` | bib | Hugo Thimonier (5 authors) | 2024 | cs.LG | v3 | T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data |
| 2102.06810 | `tian2021understanding` | generated | Yuandong Tian (3 authors) | 2021 | cs.LG | v4 | Understanding self-supervised Learning Dynamics without Contrastive Pairs |
| 2610.07540 | `toso2026preserving` | bib | Leonardo F. Toso (4 authors) | 2026 | cs.LG | v1 | Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models |
| 2507.02915 | `tuncay2025audio` | bib | Ludovic Tuncay (4 authors) | 2025 | cs.SD | v2 | Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning |
| 2611.12141 | `upadhyay2026time` | draft | Rishabh Upadhyay (1 authors) | 2026 | cs.LG | v1 | Do Time-Series Foundation Models Forecast Index-Futures Returns? A Preregistered Evaluation of Models, Metrics, and Input Representations |
| 2103.06944 | `vanmiltenburg2021preregistering` | generated | Emiel van Miltenburg (3 authors) | 2021 | cs.CL | v2 | Preregistering NLP Research |
| 2610.09647 | `wang2026rank` | bib | Zhaohui Geoffrey Wang (1 authors) | 2026 | cs.LG | v1 | When Rank Rises as LLMs Degrade |
| 2611.27871 | `wang2026world` | draft | Yuan Wang (2 authors) | 2026 | quant-ph | v1 | World Models for Learning Quantum Many-Body Dynamics |
| 2205.06226 | `wen2022mechanism` | generated | Zixin Wen (2 authors) | 2022 | cs.LG | v3 | The Mechanism of Prediction Head in Non-contrastive Self-supervised Learning |
| 2605.08241 | `wilson2026tinyssl` | bib | Bibin Wilson (1 authors) | 2026 | cs.CV | v1 | TinySSL: Distilled Self-Supervised Pretraining for Sub-Megabyte MCU Models |
| 2609.32481 | `xie2026jepa` | bib | Peng Xie (2 authors) | 2026 | cs.CV | v1 | JEPA Learns What the Mask Leaves Unrecoverable |
| 2409.06612 | `xu2024label` | generated | Isaac Xu (3 authors) | 2024 | cs.LG | v1 | Label-free Monitoring of Self-Supervised Learning Progress |
| 2611.12137 | `xu2026good` | generated | Anran Xu (1 authors) | 2026 | cs.LG | v1 | Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs |
| 2611.28777 | `yang2026pretraining` | draft | Fuming Yang (2 authors) | 2026 | cs.LG | v1 | Pretraining Representation Lottery Determines Fine-tuning Generalization |
| 2611.27299 | `yang2026re` | generated | Yijian Yang (14 authors) | 2026 | cs.RO | v1 | Re-JEPA: Coupling Representation Prediction and Signal Reconstruction for State-Conditioned EMG Tracking |
| 2102.11005 | `you2021logme` | generated | Kaichao You (4 authors) | 2021 | cs.LG | v3 | LogME: Practical Assessment of Pre-trained Models for Transfer Learning |
| 2210.00638 | `ziyin2022shapes` | generated | Liu Ziyin (4 authors) | 2022 | cs.LG | v2 | What shapes the loss landscape of self-supervised learning? |
| 2006.06882 | `zoph2020rethinking` | generated | Barret Zoph (7 authors) | 2020 | cs.CV | v2 | Rethinking Pre-training and Self-training |