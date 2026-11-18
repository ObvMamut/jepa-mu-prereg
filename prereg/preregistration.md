# Pre-registration `prereg-v1`: the μ pre-flight gauge for JEPA pretraining benefit

**Status: FROZEN.** Frozen at gate 1 on 2026-11-18 UTC. The freeze commit, which contains this
file's final version, is tagged prereg-v1; the tag message carries that commit's hash and
sha256(prereg/MANIFEST-v1.sha256) (05 §4.3 step 4). Earlier drafts of this file exist in the
history and are not the pre-registration.

**Decisions made before the freeze**, all on 2026-11-18:

- the user's five G1-checklist decisions (gate-ledger Entry 5; §16.1);
- the user's answers to the eight pre-freeze closure questions Q1–Q8, each the closure
  register's recommended option 1 (§16.2);
- the user's decision on the P0 saturation finding: **freeze as filed and disclose**, with
  `frac_unstable_eq` an exploratory secondary (§16.3, §18);
- the user's choice of the private remote, `ObvMamut/jepa-mu-prereg` (§16.3, §2).

The text below follows all of them. The rules listed in §16.4 are **not** user decisions: they
are executor readings, executor pins and controller rulings, frozen as written and still
pending the user's confirmation. The user, who stepped away and asked the project to proceed
autonomously, reviews them after the tag and before any GPU run. A rejection is filed as a
dated amendment of its own series before any GPU run (§2, §16.4). The G1 freeze itself will be
gate-ledger Entry 6, which records that the user had not reviewed the §16.4 items at the
tag.

---

## 0. How to read this document

**What this is.** The study asks whether a quantity computed on a CPU before any training
predicts where JEPA pretraining helps. That claim is only as strong as the proof that the
predictions were filed first. This document is that filing. It fixes, before any GPU run:

- the code that computes μ, and every input definition that code depends on;
- the predictions it produced for every dataset that could ever enter the grid;
- the thresholds that will score those predictions;
- the instruments that will measure the outcomes;
- the rules that may still change the grid later, which may read only timing.

Anyone can then check, mechanically, that nothing moved after the outcomes became visible
(§2).

**What binds.** Where this document quotes a binding file, the binding file is the
authority, and the quote must match it. Four tests in `tests/test_prereg.py` check the quotes
and copies that matter most. Each parses the files at run time, with HTML comments removed, and compares
after whitespace is normalized:

- `test_thresholds_verbatim`: the ten threshold paragraphs of RQ §4 (one **Quantitative
  prediction** and one **Falsification** per hypothesis) must equal those of §5 here.
- `test_glosses_verbatim`: every marked gloss of RQ (a blockquote that opens `**Gloss (`) must
  appear in this document, and every gloss copied here must equal a gloss of a binding file
  (RQ, ED, DM or `research/constraints.md`). The glosses are how the user's readings of the
  binding text are recorded, so a reading cannot drift between the binding file and this copy.
- `test_predictions_inlined`: the CSV inlined in §7 must equal `prereg/predictions-v1.csv`
  byte for byte.
- `test_manifest_inlined`: §19 must hold exactly one ```` ```text ```` block equal to
  `prereg/MANIFEST-v1.sha256`, followed by `sha256sum`'s line for it; every other
  ```` ```text ```` block in §19 is that hash line; and no bracketed freeze placeholder may
  remain anywhere in this file (§2 step 2 relies on it).

Other quotes in this document are not machine-checked. Where this document summarizes a spec
(`docs/architecture/0*.md`), the spec *at the freeze commit* is the full statement, and the
pointer names the section.

**Who decided what: the status markers.** A rule here carries one of four markers, because
the rules have different authority and a reader must be able to tell them apart:

- **User decision** (older glosses say "user-approved"): the user ruled, on the date given,
  usually by AskUserQuestion at a checkpoint. Only these change the reading of a binding file.
- **Controller ruling**: the agent that runs the project ruled, interpreting a binding text or
  a user decision. The user has not ruled on it unless the text says so.
- **Executor pin** or **executor reading**: written by an implementing or documenting agent
  where the binding files leave a choice open, and accepted by the controller. The closure
  register's class A means "the executor writes the value; the user sees it at the G1
  checklist" (register, "How to read this"). This freeze proceeds before the user has seen
  them (§16.4 says why and what follows), and §16.4 lists every one still marked for the
  user's confirmation, with the controller rulings the user has not ruled on.
- **Spec**: a choice the specs derived from the binding files or the source paper, with no
  ruling.

**Abbreviations.** "01" … "07" and "99" are `docs/architecture/01-model.md` …
`07-mu-estimator.md` and `99-redteam-report.md`. "RQ" is
`research/question/research-question.md`; "ED" is `research/question/experiment-design.md`;
"DM" is `research/question/decision-memo.md`. "Ledger" is `results/gate-ledger.md`. "Dn" is
decision n of 07 §4.

**Placeholders, and where freeze-time values live.** Values fall into three groups:

- **Measured now, on the freeze candidate** (controller ruling, 2026-11-18, progress record
  "Ruling (placeholders)"). The *freeze candidate* is HEAD `f21e44b` with this document's
  round-3 edits in the working tree, measured at about 18:33Z (laptop clock). Later commits up
  to the freeze (`0713a78`, `ea1c74f`, `4ea7d58` and the freeze commit itself) change only
  this file, `tests/test_prereg.py`, `docs/`, `research/` and (in the freeze commit) the
  uncertified `prereg/MANIFEST-v1.sha256`, never a certified byte (the
  frozen code, the outputs, the dataset manifests, `uv.lock`), so a check run on the
  candidate holds for the freeze commit. The freeze script checks that mechanically with
  `git diff --quiet f21e44b <freeze commit> -- $(cut -c67- prereg/MANIFEST-v1.sha256)`, which
  must exit 0, and ledger Entry 6 records the result. These checks are written in
  full here: the `frozen_paths()` re-run and the empty-diff check (§3), the `uv.lock` hash and
  the versions (§14), the frozen-set log since P0 (§15 part C), the dataset manifests' last
  change and the determinism test (§18), and the re-check of the specs' stale wording (§17).
- **Written by the freeze step: exactly three bracketed placeholders.** The status line at the
  top (the freeze date), the manifest's contents and its sha256 (§19), and the arXiv version of
  2610.02344 (§17). Each value exists before the freeze commit, and the controller's freeze
  script fills all three. None may remain after it: the frozen file contains no placeholder.
- **Existing only after the freeze commit: not in this file.** A file cannot contain the hash
  of the commit that contains it, or anything that happens after that commit. The commit hash
  and the tag time go in the tag message and ledger Entry 6; the GitHub receipt time, the
  fresh-clone check at the freeze commit and the worktree `sha256sum -c` at the tag go in
  Entry 6 (§2). **Results at the freeze commit itself are in Entry 6.**

Every value that P0 produced is already filled in.

**Where 05 §4.2's frozen-artifact list is covered.**

| 05 §4.2 item | What it freezes | Section here |
|---|---|---|
| 1 | μ pipeline code | §3, §19 (manifest) |
| 2 | Pipeline spec | §4 |
| 3 | Predictions, over the whole candidate pool | §7 |
| 4 | Thresholds, verbatim, and the H2 threshold rule | §5, §6 |
| 5 | Controls (H5 baselines) | §8 |
| 6 | Recipe parametrization | §9 |
| 7 | Measurement protocol | §10 |
| 8 | AudioMNIST licence-contingent swap rule | §12.1 |
| 9 | Training protocol (the [PIN:G1] rules of 02) | §10.7 |

The plan's Task 15 Step 2 adds: the SC-A/B/C rule (§11), the alternates swap rule (§12.2),
the D9 scope risk (§13), the environment (§14), the pre-freeze deviations log (§15), and what
was observed at freeze time (§18). §16 records the user's decisions and lists what is still
pending for the G1 checklist.

---

## 1. The question, and what this freeze does and does not cover

The binding question (RQ §1, from DM §4.1), quoted:

> **Does the stability ratio μ = γ/σ of Drive-vs-Decay (arXiv:2610.02344) — computed on CPU
> before any training, with the full μ pipeline (tokenizers, mask distributions, aggregation
> statistic = unstable-mode count primary) frozen, code-hashed, and timestamped before the
> first GPU run — predict, under pre-registration, the within-domain rank-ordering and
> within-domain balanced sign of JEPA-pretraining benefit over matched from-scratch training
> (plateau-stopped, total-compute-matched, equal-tuning-budget arms; frozen linear probe at a
> fixed layer as primary endpoint) across a 3-backbone × 8-dataset grid spanning time series
> (UCR/UEA, test n ≥ 1000), audio (SpeechCommands at pilot-fixed ≤32×32-equivalent
> tokenization), and cheap-end tabular (≤0.5 A100-h-class) datasets — with μ's incremental
> predictive power reported over trivial baselines (dataset size, spectral-decay slope,
> intrinsic dimension, side-ablated μ) and a one-epoch training diagnostic, every null
> localized by the pre-registered three-link mediator chain (μ → early rank/collapse
> trajectory → benefit), and μ's factorized data-side × predictor-side structure tested
> against a pre-registered variance decomposition of the benefit grid (backbone main +
> dataset main + interaction)?**

Three marked glosses in RQ §1 bind its reading, copied verbatim below with their markers. In
short: "cheap-end tabular (≤0.5 A100-h-class)" is replaced by the pilot-timing rule, because
every candidate tabular set exceeds 0.5 A100-h (T-JEPA's Table 11, arXiv:2410.05016); the grid
may shrink from 8 datasets to 7, only by the outcome-blind degradation rule of 05 G3 (§12.2);
and the thresholds of RQ §4 stay unchanged in either case. *Why copy them in full:* a gloss is
how a binding sentence that cannot be met as written gets a recorded reading without being
edited. The frozen copy must carry the reading exactly, or the freeze would certify a question
whose meaning could still move.

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "cheap-end tabular (≤0.5
> A100-h-class)" cannot be met as written. T-JEPA's Table 11 (arXiv:2410.05016) gives every
> candidate classification set more than 0.5 A100-h: Adult 0.84, Helena 1.03, Jannis 1.27.
> "Cheap-end" is therefore fixed by the pilot-timing rule. The three tabular IDs are
> chosen at gate 3 from measured pilot timing, among rows whose μ prediction was filed at
> gate 1. Record: `docs/architecture/07-mu-estimator.md` §8 item 10; experiment-design §1
> and §6 row 10 (budget risk for P5).

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of the same
> day. The grid may shrink from **8 datasets to 7** (3 time series + 2 audio + 2 tabular,
> 21 cells), and only by one route.
> - *The route.* If the gate-3 pilot projects total spend above 180 h, a pre-registered,
>   outcome-blind rule drops the tabular slot with the highest pilot-projected cost. Only
>   if that is not enough is the LR sweep cut to 2 points (experiment-design §1, §4 and §6
>   glosses).
> - *What stays.* Every domain keeps ≥ 2 datasets, and the three domains, the backbones
>   and the arms are unchanged.
> - *The thresholds in §4 are unchanged,* including H2's absolute "< 12 sign-resolvable
>   cells → underpowered", which then counts out of 21 cells. Each per-domain statistic
>   runs on that domain's actual cells (`docs/architecture/04-evaluation.md` §7.1).
> - Record: `docs/architecture/07-mu-estimator.md` §8 item 13;
>   `docs/architecture/05-experiments.md` G3.

> **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of 2026-11-18. This
> supersedes the route in the 2026-11-09 gloss above, which said "projects total spend
> above 180 h".
> - *The user's words* (2026-11-09) were: "If the gate-3 pilot projects over 180 h, drop
>   to 2 tabular slots first (still ≥ 2 datasets per domain), then cut LR-sweep breadth."
> - *The test* (2026-11-18). The route is taken only if the gate-3 budget test fails.
>   That test needs both (i) the projected training matrix ≤ 180 h and (ii) the all-in
>   projection (the matrix plus the reserve-funded LR sweeps and fixed-horizon
>   continuations) ≤ 240 h.
> - *The order* (2026-11-18). SpeechCommands is subsampled first. Only then is a tabular
>   slot dropped, and only then is the LR sweep cut. Which tabular slot (the costliest,
>   ties by byte order) is an executor pin accepted by the controller, not a user ruling.
> - The 8 → 7 datasets, 21 cells, and unchanged thresholds of the gloss above stand. At
>   planning rates no slot is dropped (experiment-design §6, 2026-11-18 gloss).
> - Record: `docs/architecture/05-experiments.md` G3.

**Two freeze stages** (05 §4.2):

- **Stage A, gate 1 (this document).** The μ pipeline, the predictions for the whole
  candidate pool, the thresholds, the instruments, and the rules that later gates may apply.
  All of it is fixed before any GPU run.
- **Stage B, gate 3 (amendment 1, later).** Which filed candidates fill each slot, the SC
  variant, the run configs, `results/cells.csv`, the queue order, the epoch caps and the
  degradation ladder (05 §5.6). Stage B chooses only among rows whose predictions are filed
  here, and only by timing. It never modifies a Stage A file.

---

## 2. Freeze mechanics: how to check this document yourself (05 §4.3–§4.4)

**The ordering problem.** A file cannot contain the hash of the commit that contains it. The
freeze resolves this with three layers: *hashes certify files, the commit certifies the
document, the tag certifies the commit.*

```mermaid
flowchart LR
    accTitle: How the gate-1 freeze certifies itself
    accDescr: The frozen files are hashed into the manifest. The manifest is inlined in this document. One commit adds the frozen set, the manifest and this document. An annotated tag stores that commit's hash and the manifest's hash. The ledger records the tag, and an external remote records when it received the tag.

    F["frozen set + outputs<br/>(§3, §7, §9, §14)"] -->|sha256sum| M["MANIFEST-v1.sha256"]
    M -->|inlined in §19| P["preregistration.md"]
    F --> C["one commit<br/>prereg: freeze mu pipeline +<br/>predictions (gate 1)"]
    M --> C
    P --> C
    C -->|hash in message| T["annotated tag prereg-v1<br/>+ sha256(MANIFEST)"]
    T --> L["results/gate-ledger.md<br/>Entry 6 (G1 freeze)"]
    T --> R["private remote<br/>ObvMamut/jepa-mu-prereg<br/>receipt time"]
```

**The procedure** (05 §4.3, plan Task 15 Steps 3–7):

1. Hash every file of the frozen set and every filed output into
   `prereg/MANIFEST-v1.sha256` (sorted, relative paths; the exact command is in §19).
2. Inline the manifest's full contents and its sha256 in §19 of this document, and fill the
   other two placeholders (the status line and the arXiv version; §0, "Placeholders").
3. Make **one commit** containing the frozen set, the manifest and this document, with the
   message `prereg: freeze mu pipeline + predictions (gate 1)`.
4. Tag it: `git tag -a prereg-v1 -m "<commit>; <date -u>; sha256(MANIFEST-v1)=<hash>"`.
5. Push the branch `phase1-p0` and the tag to the private remote **`ObvMamut/jepa-mu-prereg`**
   (github.com/ObvMamut/jepa-mu-prereg), which records when it received the tag. The push is a
   freeze step, not an option (05 §4.3 honesty note; plan Task 15 Step 6). The user chose the
   name and that the repository is private (user decision, answered 2026-11-18T17:59:24Z by
   the session transcript, `docs/audits/g1/timeline.md`; §16.3). Pushing the branch puts this file's
   earlier drafts on the remote as well, as the status line says: they are history, not the
   pre-registration.
6. Append Entry 6 (the G1 freeze) to the ledger (plan Task 15 Step 7). It records:
   - the tag, the commit hash, the tag time and the remote's receipt time, with the raw
     responses archived (below);
   - the worktree check at the tag (`sha256sum -c prereg/MANIFEST-v1.sha256` in a scratch
     `git worktree` of `prereg-v1`), `verify`'s exit status, and the fresh-clone check at the
     freeze commit;
   - that **the user had not reviewed the §16.4 items at the tag**, which are frozen as
     written and pending the user's confirmation, and how a rejection is filed (below and
     §16.4);
   - the "Correction of Entry 5" (99 §6.5 line 28; §16.4) and the corrected section references
     of the ledger's header, which are not edited in place because the ledger is append-only
     (controller ruling, 2026-11-18: closure register A66 is not applied as an edit);
   - the facts §16.4 items 19–23 list, which until then live only in the controller's working
     file.

**How a skeptic checks it.** Each step names what it proves.

1. `git show prereg-v1` prints the tag message: the commit hash, the UTC date and
   `sha256(MANIFEST-v1)`.
2. Check out that commit. `sha256sum prereg/MANIFEST-v1.sha256` must equal **both** the hash in
   the tag message **and** the hash printed in §19, and the manifest's contents must equal the
   block inlined in §19 (`tests/test_prereg.py::test_manifest_inlined` checks the last two
   mechanically). *Why this comes first:* without it, the next step shows only that the files
   match *a* manifest. These comparisons tie that manifest to the tag and to this document, and
   they are what closes the manifest's blind spot (§19).
3. `sha256sum -c prereg/MANIFEST-v1.sha256` must report every line OK. The files are then
   byte-identical to what was certified.
4. Build the pinned environment and re-run the pipeline:

   ```sh
   uv sync --frozen
   env -i HOME="$HOME" PATH="$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     uv run --frozen python -I -m jepa_mu.mu.verify --hash-only
   env -i HOME="$HOME" PATH="$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     uv run --frozen python -I -m jepa_mu.mu.verify
   ```

   `env -i` starts from an empty environment; `HOME` and `PATH` are passed so that `uv` finds
   its cache and the interpreter, and the three thread counts are the ones `predict.py` also
   hard-sets (06 §2.1's "the pinned variables").

   The full `verify` re-hashes the frozen set, checks the filed outputs against
   `prereg/mu-v1/OUTPUTS.sha256`, then re-runs the pipeline into scratch space and compares
   every output byte (§3). Use `uv run --frozen` for every call, never a bare `python`: the
   manifest certifies `uv.lock`'s bytes, not what is installed, and `uv run --frozen` is what
   makes the interpreter and libraries the locked ones, as they were at P0 (§14; 06 §7.3).
   `env -i` keeps the BLAS and CPU-dispatch variables unset (`OPENBLAS_CORETYPE`,
   `NPY_DISABLE_CPU_FEATURES`, `OMP_*`, `MKL_*`), as they were in the harness shell that ran
   P0 when checked afterwards (P0's log does not record environment variables; §14), because the frozen
   code pins only the thread counts (§14; 06 §2.1).
5. *Optionally, the recipes table.* `uv run --frozen python -m jepa_mu.models.param_report
   --out <scratch>/recipes-v1.csv`, then `cmp` it with `prereg/recipes-v1.csv`. Write to a
   scratch path: since `f21e44b` the script refuses an existing `--out` unless given `--force`,
   and its output bytes are unchanged by that fix (§9).

Four conditions apply to step 4:

- **Run every command from the repository root.** `predict`'s `--out` and `--fixture` are
  relative paths that resolve against the working directory. (`verify` resolves its own path
  flags against `--repo-root`, which defaults to the checkout, so it is safe anywhere; `predict`
  is not.) The fresh-clone checks of the pre-P0 commits found this (below).
- **A cold `uv` cache needs the network.** `uv sync --frozen` on a machine that has never
  built this environment downloads about 3.5 GB of wheels from `download.pytorch.org` (torch
  and its CUDA libraries, used by training, not by μ). On this machine that took 10 min 51 s.
  No key or account is needed.
- **It needs the data.** The re-run reads `data/processed/`, which is not in git. Rebuild it
  first with the data registry (`uv run --frozen python -m jepa_mu.data.registry fetch --all`,
  then `verify --all`). On a checkout that carries the committed manifests, the downloads must
  match the recorded raw hashes, and every rebuilt processed file must match the recorded
  `processed_sha256`; any difference is an `IntegrityError`, never a re-pin (03 §8.2;
  `registry.py`'s docstring).
- **Bit-identity is claimed on this machine only** (06 §6.1; §14). On other hardware or another
  BLAS build the hashes in the manifest still check, but the re-run may differ in the last bits
  of a float.

**Fresh-clone checks before P0.** Three times, a scratch `git clone` was built with
`uv sync --frozen` and checked with `make check`, the fixture run against its golden CSV and
`OUTPUTS.sha256` digest, and `verify` on the fixture. Each was reproducible: at `82821dc` (698
tests passed, 1 network test deselected; cold cache), at `a2216a5` (732 passed) and at
`81a9bec` (739 passed), the commit P0 ran at. Source: the controller's progress record, a
working file outside git (§16.4 item 21 asks that Entry 6 carry such facts into the repository).
The same check at the freeze commit itself can run only after that commit exists; it is run
after the tag and recorded in Entry 6.

**Honesty note** (05 §4.3). A local git timestamp is good evidence, not proof: a determined
forger can backdate a commit. The independent evidence is the remote's receipt time for the
tag. The paper will state exactly what was done and claim no more.

**The clock behind every timestamp here.** Every time in this document (commit times, the P0
log, the progress record's decision times) is the laptop's local clock. On 2026-11-18 the
controller measured it at about **328 s behind** GitHub's server clock: local 18:30:44Z against
the `Date` header 18:36:12 GMT of a response from api.github.com. The ordering of the local
timestamps among themselves is unaffected. The GitHub receipt time is the authoritative
external timestamp.

**Where the receipt time is recorded, and what a skeptic can check.** In gate-ledger Entry 6,
not here, because it exists only after the commit that freezes this file. It is the
server-side `created_at` of the push (CreateEvent) for tag `prereg-v1` in
`gh api repos/ObvMamut/jepa-mu-prereg/events`, read promptly after the push, because that
events list is short-lived (plan Task 15 Step 6).
`gh api repos/ObvMamut/jepa-mu-prereg/git/refs/tags/prereg-v1` confirms the tag's target but
carries no timestamp. Entry 6 archives **both raw JSON
responses verbatim**. Their limits, stated plainly:

- The remote is private, so nobody outside the project can query it now.
- The events list does not keep old events, so even after the repository is opened, a skeptic
  can no longer fetch the original CreateEvent from GitHub. Until then, and after, the archived
  JSON is the project's own record of GitHub's answer: self-reported.
- What anyone can check once the repository is opened: that the remote's tag `prereg-v1`
  points to the commit the tag message names, and that this commit's tree passes steps 2–4
  above. That proves *what* was frozen. *When* rests on the archived receipt time and the
  commit's own (local) time.

**Amendments are append-only** (05 §4.4). Each is `prereg/amendment-{n}-{reason}.md`, with an
updated manifest `MANIFEST-v1.{n}.sha256` and a tag `prereg-v1.{n}`, made by the same
procedure. The gate-3 grid freeze is amendment 1. Every later deviation (a swap under the
alternates rule, a degradation-ladder step) is its own numbered amendment. It states what
changed, why, which pre-listed rule authorized it, and **what had already been observed at the
time**. An amendment filed after seeing partial results must say so, and the analysis treats
everything it touched as exploratory.

**A separate series for the G1 confirmations: amendment 0** (controller ruling, 2026-11-18,
restating the ruling to freeze before the user's review; progress record). The §16.4 items are
frozen as written, pending the user's confirmation. If the user rejects one after the tag, the
rejection is filed as a dated entry in **`prereg/amendment-0-g1-confirmations.md`**, tagged
**`prereg-v1.0.1`**, by the same commit-tag-push-ledger procedure, and only with the user's
written approval (A07, §10.7). It must be filed **before any GPU run**. The number is 0, not 1,
so that it can never collide with "the gate-3 grid freeze is amendment 1" (here and in 05
§4.4), which stays as written. A rejection made after the first entry is tagged is a further
dated entry of the same file and takes the next tag of the series (`prereg-v1.0.2`; an executor
reading of the ruling, §16.4 item 11). *Why integrity holds:* before any GPU run no benefit
data can exist, so a rejection can be informed by P0's μ values and by nothing else, and the
entry's "what had already been observed" reads exactly that: "P0's μ values; no benefit".

---

## 3. The frozen code set (05 §4.2 item 1)

**Definition.** The frozen code set is the **computed transitive in-repo import closure** of
`jepa_mu.mu.*` (`predict`, `verify`, `reader`, `spectrum`, `predictor_side`, `aggregate`,
`controls`), plus `src/jepa_mu/data/tokenizers.py` and `src/jepa_mu/data/masks.py`, plus every
file under `configs/mu/` and `configs/backbones/`. It is produced by
`jepa_mu.mu.verify.frozen_paths()`, not listed by hand. Its roots are every module in
`src/jepa_mu/mu/` plus those two data files.

**How the closure is computed** (`verify.py`'s docstring). Each root file is parsed with
`ast`, never imported. Every `import jepa_mu…` or `from jepa_mu… import name` anywhere in it,
including inside functions, is resolved to a file under `src/`. Every package `__init__.py`
on the way is included, because importing a module runs its parents. An in-repo name that
resolves to no file raises an error, because an import the walk cannot see would be an
unhashed dependency. For the same reason the walk raises, by syntax, on every way of loading
code it cannot read: the names `__import__`, `exec`, `eval`, `compile` and `__builtins__`, any
attribute named `__import__` or `import_module`, and any import of `importlib`, `runpy` or
`builtins` (controller rulings, Task 13 fix rounds 2–3, commits `a2216a5` and `81a9bec`; no
closure file needs one). Edits of `sys.modules`, `getattr` with a computed name, unpickling and
file reads are out of a syntactic walk's reach and are stated as such. For file reads,
`verify.py`'s docstring records that the only files μ reads are `pipeline.yaml`, the backbone
YAMLs and the data root, whose manifests are hashed. Third-party code is outside the closure;
`uv.lock` pins it (§14).

**Why computed, and why it is larger than "the μ directory".**

- The pipeline includes its inputs' definitions, or the freeze is a fiction (05 §4.2 item 1).
- `models/recipes.py` turns the hashed backbone YAML into μ's `d_fam`, `pred_dim` and init
  std. If it were outside the set, it could change after the freeze while every hashed file
  stayed identical, and the claim "a hostile reviewer re-runs the pipeline and gets the same
  bytes" would fail (01 Flag 24; 01 §6.6 item 7).
- A hand-written list would silently miss such a file. The computed list cannot: `verify`
  reports any closure file the manifest does not list as `UNLISTED`, so a new in-repo import
  added to μ's code after the freeze fails the check. After the freeze, that is a deviation,
  by design.
- **The data layer is deliberately outside it** (controller ruling, Task 13 fix round 1;
  99 §6.5 line 26; 03 §7, 06 §2). μ reads its inputs through `jepa_mu.mu.reader`, a small
  frozen module that uses numpy and the standard library only, and no longer through
  `jepa_mu.data.registry`. The registry, `splits` and scikit-learn are therefore not in the
  closure. Why: the bytes μ reads are pinned by the hashes the dataset manifests record, and
  the manifests are pinned in §19, so the registry's code adds nothing to reproducibility. Had it
  stayed in the closure, every later data-layer fix would have failed Phase 2's
  `verify --hash-only`.

**The closure (informational).** Computed on 2026-11-18 at `e078d6e` (fix round 2's base) and
again on the freeze candidate (below) with `uv run --frozen python -I -c "from jepa_mu.mu.verify
import REPO_ROOT, frozen_paths; …"`: 21 files, the same list that P0's run script printed at
`81a9bec` ("frozen set clean (21 files)", `docs/audits/p0/p0-run-2026-11-18.log`). The
manifest in §19 is the record. This list is shown only so that a reader sees what the closure
contains. Its third-party imports are numpy, scipy, threadpoolctl and yaml, and nothing else.

```text
configs/backbones/b1.yaml          src/jepa_mu/mu/__init__.py
configs/backbones/b2.yaml          src/jepa_mu/mu/aggregate.py
configs/backbones/b3.yaml          src/jepa_mu/mu/controls.py
configs/mu/pipeline.yaml           src/jepa_mu/mu/predict.py
src/jepa_mu/__init__.py            src/jepa_mu/mu/predictor_side.py
src/jepa_mu/data/__init__.py       src/jepa_mu/mu/reader.py
src/jepa_mu/data/masks.py          src/jepa_mu/mu/spectrum.py
src/jepa_mu/data/tokenizers.py     src/jepa_mu/mu/verify.py
src/jepa_mu/models/__init__.py     src/jepa_mu/utils/__init__.py
src/jepa_mu/models/recipes.py      src/jepa_mu/utils/hashing.py
                                   src/jepa_mu/utils/numeric.py
```

**Unchanged since P0, checked on the freeze candidate** (§0, "Placeholders"). On 2026-11-18
(18:33Z, laptop clock) at HEAD `f21e44b` with round 3's edits in the working tree; no later
commit changes a certified byte (§0):

- `frozen_paths()` (the command below) prints the same **21 files** as above, and the same
  list as P0's run script at `81a9bec`;
- `git diff 81a9bec HEAD --` over those 21 files, `data/manifests` and `uv.lock` is empty, and
  so is `git log 81a9bec..HEAD` over the same paths; `git status` shows no uncommitted change
  to any of them;
- P0's outputs (`prereg/predictions-v1.csv`, `prereg/recipes-v1.csv`, `prereg/mu-v1/`) are
  unchanged since the commit that filed them, `19459bd`.

Between this tree and the freeze commit only this file's three placeholders and
`prereg/MANIFEST-v1.sha256` change, and neither is a certified file, so these results hold for
the freeze commit. The outputs filed here were therefore produced by exactly
the code this section lists.

```sh
uv run --frozen python -I -c "from jepa_mu.mu.verify import REPO_ROOT, frozen_paths; \
print('\n'.join(str(p.relative_to(REPO_ROOT)) for p in frozen_paths()))"
```

**What else the manifest covers** (05 §4.2, plan Task 15 Step 3; §19), beyond the code set:
the dataset manifests `data/manifests/*.json` (03 §8.1, including every raw and processed hash
and each licence), the μ outputs `prereg/mu-v1/**`, `prereg/predictions-v1.csv`,
`prereg/recipes-v1.csv`, and `uv.lock`.

**How the preprocessing is pinned, and how 03 §8.2 check 6 is met.** Check 6 (the freeze
audit) asks for the sha256 of "the full tokenizer + mask + μ-input code path and of all
manifests". The tokenizer, the masks and the μ code are hashed directly, as files of the
closure. The preprocessing code (the z-normalization, the log-mel spectrogram, the tabular
one-hot and level maps) is **not** a file of the closure, since the reader ruling took the data
layer out. It is pinned **indirectly**, through each dataset manifest:

- `prep_version` is the sha256-12 of the prep function, its module, the shared data-layer
  helper modules and its config (`registry.py`'s docstring; 03 §7). A change to the
  preprocessing code produces a new `prep_version` and a new `processed/<slug>/<prep_version>/`
  directory, which the hashed manifest does not name.
- `processed_sha256` and `split_sha256` record the exact bytes of `train.npz` and of the two
  index files, and the reader refuses any file whose hash differs.

So check 6 is met for the code that μ executes, and for the preprocessing through the hashes of
what it produced. A reviewer who wants the preprocessing source itself must take it from the
freeze commit, where the registry recomputes the recorded `prep_version` and rebuilds the same
bytes (§2).

---

## 4. The pipeline spec (05 §4.2 item 2; 07; 03 §1b)

### 4.1 The estimator at a glance

μ is specified from the paper's equations (arXiv:2610.02344). Its released code is used as a
test oracle on an exact fixture and is never copied, because its image estimator differs from
the paper's validated form and `image/` is CC BY-NC 4.0 (07 D14, §6; ED §2 gloss; 07 §8
item 6).

```mermaid
flowchart LR
    accTitle: The frozen mu estimator
    accDescr: The data side turns a pinned train subsample and a pinned mask distribution into per-mode ratios r_k. The predictor side turns 64 pinned initialisation draws into per-mode factors t_l. Each pair's product is compared strictly with 1, and the per-draw counts are averaged into the primary statistic and its secondaries.

    X["train subsample<br/>n = min(n_train, 20,000), rng(0)<br/>raw tokens, flattened, float64"] --> DS["uncentred Σ, masked moments<br/>eigh → a_k, c_k<br/>r_k = |c_k| / a_k"]
    MK["masks.py, 1,024 draws<br/>fresh rng(12345) per row"] --> DS
    MK -->|p_tgt| PS
    I["64 init draws, fresh rng(0)<br/>W_in, W_out trunc_normal(0.02)"] --> PS["W_p = W_out·W_in, SVD → s_ℓ<br/>t_ℓ = p_tgt / s_ℓ"]
    DS --> U["per draw: |U| = #{(k,ℓ): fl(r_k·t_ℓ) > 1}"]
    PS --> U
    U --> A["mean over draws:<br/>unstable_count (primary)<br/>mu_max, frac_unstable (secondaries)"]
```

| Decision | What it pins | 07 section |
|---|---|---|
| D1 | μ_kℓ = r_k·t_ℓ, eigenvector pairing on the data side, every valid data mode × every valid predictor mode. U = {(k, ℓ) : μ_kℓ > 1}, **strict**, as the IEEE-754 binary64 product rounded to nearest. **Primary statistic: `unstable_count` = \|U\|.** Pre-listed secondaries, reported and never promoted: `mu_max` and `frac_unstable` = \|U\| / (valid pairs). Audit counts at 1 ∓ 1e-6. Report-only: `r_tight_tilde`; upstream's sorted count on the anchor row only | D1 |
| D2 | Data space: raw tokens of the train split, flattened, float64; Σ is **uncentred** (Eq. 2). The centred spectrum `lam_centred` is computed for control C2 only and never enters μ | D2 |
| D3 | Masks: 1,024 draws per row from a **fresh** `default_rng(12345)` per row; mask moments ρ = E[m₁], P = E[m₁m₁ᵀ]; the anchor's multiblock mask uses one independent batch of 256 per draw, first sample kept; replicate stream `rng(12346)` on the mask-ratio grid only | D3, D13 |
| D4 | Data factor: Σ₁₁ = Σ ⊙ P, Σ_X1 = Σ·diag(ρ); `scipy` `eigh(Σ₁₁)` → a_k, v_k; c_k = v_kᵀΣ_X1v_k; r_k = \|c_k\|/a_k | D4 |
| D5 | Predictor factor: W_p = W_out·W_in; singular values s_ℓ (R5); t_ℓ = p_tgt/s_ℓ, with p_tgt the mean target fraction of the same 1,024 draws | D5 |
| D6 | Predictor init: in/out projections `trunc_normal_(std 0.02, a = −2, b = 2)`, bias 0; 64 draws from a fresh `default_rng(0)` per cell; a gain g multiplies both maps on the init-gain smoke rows only | D6 |
| D7 | Exclusion: a mode is excluded iff its value is ≤ 1e-12 × the largest (a_k on the data side, s_ℓ on the predictor side), and every exclusion is reported | D7 |
| D8 | Aggregation: every statistic per draw first, then the mean over the 64 draws (with SD, min, max) | D8 |
| D9 | Init-time only; μ after predictor equilibration is not computed. The pipeline trigger (§13) | D9 |
| D10 | Side ablations C4 and C5 against grid-wide geometric means (§8) | D10 |
| D11 | H3b predictor-side scalar T_b per backbone (§7) | D11 |
| D12 | The EMA schedule is a frozen recipe pin and **not** a μ input | D12 |
| D13 | The anchor mask constants, the two smoke grids, the smoke-pair rule and θ\* (§6) | D13 |
| D14 | Specified from equations; upstream code as oracle only | D14 |
| D15 | Output provenance: one canonical JSON per cell; the CSV is a pure projection of them | D15, §7 |

**Determinism** (06 §6.1). The pipeline is CPU-only, float64 and single-threaded. `predict.py`
sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `"1"` before numpy
loads, runs inside `threadpoolctl.threadpool_limits(1)`, and asserts one thread per pool. It
must be bit-identical across invocations and across `uv sync --frozen` rebuilds on this
machine. Every number it uses is read from `configs/mu/pipeline.yaml`, and where a frozen
module holds the same constant the two are asserted equal.

### 4.2 The candidate pool (03 §1b.2)

**Why a pool.** Gate 3 may swap a slot for a pre-listed alternate, using pilot timing only.
If a swap target had no prediction on file, one would have to be computed after timing was
seen, which reopens the forking paths this freeze closes. So every row that *could* run is
predicted now (05 §4.2 item 3). 37 rows: 8 primary, 1 anchor, 11 alternate, 17 smoke (7
mask-ratio settings, report-only, and 10 init-gain settings, the G2 candidates).
`predictions-v1.csv` therefore has 20 × 3 + 17 × 1 = **77** lines plus its header. The rules
R1–R9 that admitted these rows were written before any alternate's data was inspected
(03 §1b.1).

| # | Slug | Role | Domain | Dataset, source, version | μ backbones |
|---|---|---|---|---|---|
| 1 | `forda` | primary | ts | FordA, UCR Archive 2018 | b1 b2 b3 |
| 2 | `elecdev` | primary | ts | ElectricDevices, UCR Archive 2018 | b1 b2 b3 |
| 3 | `pendigits` | primary | ts | PenDigits, UEA Multivariate 2018 | b1 b2 b3 |
| 4 | `sc35` | primary | audio | SpeechCommands v0.02, 35 classes (SC-A, full train) | b1 b2 b3 |
| 5 | `audiomnist` | primary | audio | AudioMNIST, GitHub repo at the commit downloaded at P0 (recorded in its manifest) | b1 b2 b3 |
| 6 | `adult` | primary | tab | OpenML id 1590, `adult` v2 | b1 b2 b3 |
| 7 | `helena` | primary | tab | OpenML id 41169, `helena` v1 | b1 b2 b3 |
| 8 | `jannis` | primary | tab | OpenML id 41168, `jannis` v1 | b1 b2 b3 |
| 9 | `cifar100` | anchor | anchor | CIFAR-100, torchvision (published 50k/10k) | b1 b2 b3 |
| 10 | `starlightcurves` | alternate | ts | StarLightCurves, UCR Archive 2018 | b1 b2 b3 |
| 11 | `wafer` | alternate | ts | Wafer, UCR Archive 2018 | b1 b2 b3 |
| 12 | `twopatterns` | alternate | ts | TwoPatterns, UCR Archive 2018 | b1 b2 b3 |
| 13 | `crop` | alternate | ts | Crop, UCR Archive 2018 | b1 b2 b3 |
| 14 | `melbournepedestrian` | alternate | ts | MelbournePedestrian, UCR Archive 2018 (has NaN, R4a) | b1 b2 b3 |
| 15 | `spokenarabicdigits` | alternate | ts | SpokenArabicDigits, UEA Multivariate 2018 (variable length, R4b) | b1 b2 b3 |
| 16 | `sc35b` | alternate | audio | SC-B: `sc35` with a stratified 50% train subsample (R8) | b1 b2 b3 |
| 17 | `sc35c` | alternate | audio | SC-C: `sc35` with a stratified 25% train subsample (R8) | b1 b2 b3 |
| 18 | `sc11` | alternate | audio | SpeechCommands v0.02, "12-class view" = 11 classes (§1b.5) | b1 b2 b3 |
| 19 | `higgs` | alternate | tab | OpenML id 23512, `higgs` v2 | b1 b2 b3 |
| 20 | `aloi` | alternate | tab | OpenML id 1592, `aloi` v1 (sparse ARFF) | b1 b2 b3 |
| 21–27 | `cifar100ctx20` … `cifar100ctx85` | smoke | anchor | CIFAR-100, mask-ratio settings of §1b.5 (report-only) | b1 |
| 28–37 | `cifar100pis0002` … `cifar100pis1000` | smoke | anchor | CIFAR-100, predictor init-gain settings of §1b.5 (the G2 candidates) | b1 |

(The table is 03 §1b.2's, copied; "§1b.5" in it means 03 §1b.5.) Three rows are expected to
equal another row bit for bit, and `predict.py` asserts it: `sc11` = `sc35` (the same clips;
only labels differ, and μ reads no labels), `cifar100ctx85__b1` = `cifar100__b1` (identical
configuration), and `cifar100pis0002__b1` = `cifar100__b1` (gain 1 is the D6 init). Published
counts and our splits are 03 §1b.3. The smoke grids' settings are §6 below.

### 4.3 Tokenizers, masks and p_tgt (03 §1b.4; ED §2)

ED §2 pins one recipe per domain: time-series non-overlapping patches with contiguous-span
masking at ratio 0.5; audio 32×32 log-mel, patch 4, two 4×4-token blocks; tabular one token
per feature with random feature-subset masking at ratio 0.5; the anchor I-JEPA multiblock.
03 §1b.4 applies those recipes row by row (copied):

| Slug | Tokenizer | T | Width / token | N | Mask kind | Masked tokens | p_tgt |
|---|---|---|---|---|---|---|---|
| `forda` | ts, p 16, tail 4 dropped | 31 | 16 | 496 | ts_span | 16 | 16/31 = 0.5161 |
| `elecdev` | ts, p 8 | 12 | 8 | 96 | ts_span | 6 | 0.5 |
| `pendigits` | ts, p 1, 2 ch, token 8c + t | 16 | 1 | 16 | ts_span, time-aligned | 8 (4 steps × 2) | 0.5 |
| `starlightcurves` | ts, p 16 | 64 | 16 | 1,024 | ts_span | 32 | 0.5 |
| `wafer` | ts, p 8 | 19 | 8 | 152 | ts_span | 10 | 10/19 = 0.5263 |
| `twopatterns` | ts, p 8 | 16 | 8 | 128 | ts_span | 8 | 0.5 |
| `crop` | ts, p 2 | 23 | 2 | 46 | ts_span | 12 | 12/23 = 0.5217 |
| `melbournepedestrian` | ts, p 2, NaN rule R4a | 12 | 2 | 24 | ts_span | 6 | 0.5 |
| `spokenarabicdigits` | ts, p 4, 13 ch, L = max train length (R4b), token 23c + t | 299 | 4 | 1,196 | ts_span, time-aligned | 156 (12 steps × 13) | 156/299 = 0.5217 |
| `sc35`, `sc35b`, `sc35c`, `sc11`, `audiomnist` | spec: 32×32 log-mel (§3.2), patch 4 | 64 | 16 | 1,024 | spec_block, two 4×4 blocks | 32 | 0.5 |
| `adult` | tab, 6 num + 8 cat one-hot | 14 | 1 (num) / ≤ 16 (cat) | 88 expected | tab_subset | 7 | 0.5 |
| `helena` | tab, 27 num | 27 | 1 | 27 | tab_subset | 14 | 14/27 = 0.5185 |
| `jannis` | tab, 54 num | 54 | 1 | 54 | tab_subset | 27 | 0.5 |
| `higgs` | tab, 28 num | 28 | 1 | 28 | tab_subset | 14 | 0.5 |
| `aloi` | tab, 128 num | 128 | 1 | 128 | tab_subset | 64 | 0.5 |
| `cifar100` | img: patch 4 | 64 | 48 | 3,072 | multiblock (07 D13), batch 256 | realized | ≈ 0.428 (exact expectation 0.428373; the pinned 1,024-draw stream gives 0.42589), computed at P0 |
| `cifar100ctx20` … `ctx85` | as `cifar100` | 64 | 48 | 3,072 | multiblock, enc scale per §1b.5 | realized | ≈ 0.428 (the oracle's 0.4353–0.4365 is one 40-batch size mix seen seven times; 07 Flag 33), computed at P0 |
| `cifar100pis0002` … `pis1000` | as `cifar100` | 64 | 48 | 3,072 | multiblock, the anchor's own configuration | realized | identical to `cifar100`'s (same mask stream) |

**Which p_tgt values are exact and which are realized.** For `ts_span`, `spec_block` and
`tab_subset` the target count is fixed per draw, so p_tgt is exact (R5, R6, 03 §3.2). The
multiblock rows' p_tgt is the mean over the pinned 1,024 draws and is filed at P0. Adult's
N = 88 is the expectation from the OpenML-declared categories; the realized widths come from
the train split at prep and are recorded in its manifest.

**The time-series span length** was an executor reading, and the user **confirmed** it at the
G1 checklist (§16.1 item 4; gate-ledger Entry 5): ED §2's "mean span 4" is the geometric
parameter p = 1/4, truncated to [1, 8] by conditioning, so the realized mean is ≈ 3.11
(01 §3.2, Flag 19).

**Filed at P0: the realized p_tgt of the multiblock rows** (the `p_tgt` field of
`prereg/mu-v1/cells/{cell_id}.json`, shown at `%.12g`):

| Row(s) | Context scale | p_tgt filed |
|---|---|---|
| `cifar100` (b1, b2, b3) | (0.8, 0.9), the anchor | 0.425888061523 |
| `cifar100ctx20` | 0.2 | 0.431991577148 |
| `cifar100ctx30` | 0.3 | 0.429718017578 |
| `cifar100ctx40` | 0.4 | **0.425552368164**, the smallest in the pool |
| `cifar100ctx50` | 0.5 | 0.426605224609 |
| `cifar100ctx60` | 0.6 | 0.427993774414 |
| `cifar100ctx70` | 0.7 | 0.428573608398 |
| `cifar100ctx85` | 0.85 (= the anchor) | 0.425888061523 |
| `cifar100pis0002` … `pis1000` (all ten) | the anchor's | 0.425888061523, identical to `cifar100`'s |

The anchor's value is the pinned-stream 0.42589 that 07 D13 and Flag 33 predicted, and that
the masks' clean-room check reproduced (0.4258880615; 99 §6.5 line 31). It lies 0.0025 below
the exact expectation 0.428373, about one Monte-Carlo SD of the 1,024-draw stream (0.0023,
07 D3), which is what one draw of the stream should look like. μ uses the stream's value, not
the expectation, because its data-side mask moments come from the same 1,024 draws (07 D5), so
both factors describe one and the same mask sample.

**Adult's realized N is 88**, the expected value: `len(lam_centred)` in
`prereg/mu-v1/cells/adult__b1.json` is 88, and (n_modes + n_excluded) / d_fam = 16,896 / 192 =
88 for `adult__b1`. Six of the 88 data modes are excluded by D7 (82 valid), which the P0 run
checked as expected (§18).

### 4.4 What the pipeline writes (07 §7, D9, D13, D15)

Into `prereg/mu-v1/`, by `uv run --frozen python -I -m jepa_mu.mu.predict --data-root data --out
prereg/mu-v1`, the command P0 ran (`docs/audits/p0/p0_run.sh`; the directory appears atomically
and is never overwritten):

- `cells/{cell_id}.json`: one canonical JSON per (pool row × backbone), `cell_id` =
  `{slug}__{backbone}`, holding every D15 field, including the per-draw factors;
- `degeneracy_report.json`: the pipeline-trigger record over the 24 primary cells (§13);
- `smoke_pair.json`: the init-gain classification, the order checks, the pair or the
  escalation, and the report-only mask-grid readout (§6);
- `OUTPUTS.sha256`: sha256 lines for all of the above and `../predictions-v1.csv`, written
  last;
- `../predictions-v1.csv`: one line per cell, 77 lines plus a header, sorted by `cell_id`,
  floats `%.12g`, JSON null as an empty field, booleans as `true`/`false`.

The CSV has **31 columns**, in this order (07 §7, Flag 37): `cell_id, dataset, backbone,
domain, role, unstable_count, unstable_count_sd, unstable_count_min, unstable_count_max,
unstable_count_eps_lo, unstable_count_eps_hi, mu_max, frac_unstable, data_side_only,
pred_side_only, pred_factor_scalar, c1_log_size, c2_spectral_slope, c3_mst_id, n_modes,
n_excluded, decoupling_residual, mu_subsample_sha256, mask_moments_sha256, frac_unstable_eq,
unstable_count_eq, mu_max_eq, pred_init_gain, theta_star_domain, h2_predicted_positive,
c3_mst_slope`. It is a pure projection of the cell JSONs: every column is a cell-file field with
the same value, and nothing is computed while writing it.

**What the pipeline reads, and through what.** Every input goes through the frozen
`jepa_mu.mu.reader` (§3; 99 §6.5 line 26). For each dataset slug the reader opens:

1. the dataset manifest `data/manifests/<slug>.json`, and only the keys it needs from it;
2. `data/processed/<slug>/<prep_version>/train.npz`, whose sha256 must equal the manifest's
   `processed_sha256["train.npz"]`. The hash is taken of the very bytes that are then parsed,
   with `allow_pickle=False`, and `x` must have the manifest's train count of rows;
3. the two train-split index files `mu_subsample.json` and `medprobe.json` in the same
   directory, each checked against the manifest's `split_sha256`.

Any failed hash, count or shape is an `IntegrityError`, a hard abort. The reader has no split
argument and no path to `val.npz`, `test.npz` or `splits/`: a reader that cannot name them cannot
read them (03 §0). The reader also refuses an index list that is not sorted, unique and inside
the train split, and `predict.py` checks each list's pinned seed and size (03 §5.1, §5.3).
`tests/mu/test_predict.py::test_reads_train_only` poisons the validation and test arrays with
NaN and checks that nothing changes, and `test_reader_mirrors_registry` checks that the reader
agrees with the registry's read path on the fixture.

---

## 5. Thresholds, verbatim (05 §4.2 item 4; RQ §4)

Each hypothesis below is RQ §4's **Quantitative prediction** and **Falsification**,
copied verbatim. They are the pre-registered values. The mechanism paragraphs stay in RQ §4.
Under each hypothesis, every RQ gloss that reads its thresholds is then copied verbatim, with
its marker, in RQ's order, and a short list says in plain words what is computed. That list is
this document's summary of the glosses and of 04 §7: where it and a gloss seem to differ, the
gloss is the authority. **The confirmatory family is exactly {H1, H2}**; H3–H5 are first-class
but secondary for multiplicity control (RQ §4; 04 §7.7). 04 §7.6 restates these thresholds as
an operational table, and that table must never drift from the text here.

**Why readings are glosses, not edits.** A threshold sentence is never edited, not even to
clarify it, because an edited threshold could not be told apart from a moved one. Where a
sentence did not say exactly what to compute, a marked gloss was appended to the binding file
instead. Each gloss names the sentence it reads, its date, and who decided it (§0, status
markers). Several glosses below correct earlier ones. The earlier ones are kept and copied too,
so that a reader can see what changed, when, and on whose authority.

The scope note that opens the user's answers to the closure questions applies to every
hypothesis below:

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q1 to Q3, Q5, Q6; scope note):**
> the user answered the pre-freeze closure questions Q1 to Q8 with their recommended
> option 1 (`docs/superpowers/phase2-prep/closure-register.md` §1). The glosses below record
> the five that read this document's hypotheses. **No threshold paragraph above changes.**
> These are readings of text that was unclear about what to compute, and each says which
> sentence it reads. The decisions on training (Q4) and budget and gates (Q7, Q8) are in
> the experiment-design and decision-memo glosses and in `research/constraints.md`.

### H1 — Off-domain rank transport (confirmatory)

- **Quantitative prediction.** Within-domain Spearman ρ(unstable-mode count, benefit effect
  size d) ≥ +0.5 in ≥ 2 of 3 domains, and the pooled hierarchical within-domain rank estimate
  (pre-registered estimator, experiment-design §8) > 0 with 95% bootstrap CI excluding 0.
- **Falsification.** Pooled estimate's CI includes 0, **or** domain-level ρ ≤ 0 in ≥ 2 of 3
  domains. (Secondary, not falsifying: the global cross-domain Spearman and its ≥ 0.7 gate,
  reported with a disattenuated companion estimate.)

The pooled estimator and its bootstrap are §10.6. The Q2 gloss reads H1's falsification
clause (and H2's):

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q2):** **H1 and H2: a wrong-signed result is falsification.** Reads "pooled estimate's CI
> includes 0" (H1) and "balanced accuracy's 95% CI includes 0.5" (H2).
> - "CI includes v" is read as "**CI lower bound ≤ v**": the interval does not lie entirely
>   above the null. H1 is falsified iff the pooled CI's lower bound is ≤ 0, or ρ ≤ 0 in ≥ 2
>   of 3 domains. H2 counts a scored domain toward falsification iff its BA CI's lower
>   bound is ≤ 0.5.
> - H1 gets the same third verdict as H2: **not supported**, when neither the pass nor the
>   falsification clause is met.
> - Why: a significantly backwards μ (a CI wholly below the null) does not literally
>   "include" it, so it would escape falsification. The pass rule is untouched, so the
>   pass clause's error rate is unchanged.

**What is computed for H1** (summary; mechanics in §10.6):

- **Pass**: ρ_dom ≥ +0.5 in at least 2 of the 3 domains, **and** the pooled estimate is > 0
  with its 95% CI excluding 0, that is, a lower bound > 0. The pass clause is read as written.
  That a pass and a falsification can then never both hold is an executor reading, marked in
  04 §7.2 for user confirmation at G1 (§16.4).
- **Falsified**: the pooled CI's lower bound is ≤ 0, **or** ρ_dom ≤ 0 in at least 2 of the 3
  domains (user decision, closure Q2).
- **Not supported**: neither of the above (user decision, closure Q2). It is reported as no
  support, never as a partial pass.
- **An undefined Spearman.** Inside a bootstrap replicate, a domain whose ρ is undefined (a
  constant μ count or a constant d over its cells) is dropped from that replicate and the
  domain weights are renormalized (user decision, closure Q6; the Q6 gloss under H5 says "the
  same rule applies to H1 and H4"). On the full data, such a domain "is reported as 'undefined'
  and meets neither that hypothesis's pass clause nor its falsification clause, and the
  scorecard discloses it" (controller ruling, 2026-11-18, 04 §7.5; made after P0's outputs had
  been read, §15 part C). At P0 all 24 primary counts are distinct (§7), so only a constant d
  could trigger it.
- **The full-data pooled point when one domain is undefined** (executor reading, this
  document, fix round 3 — for user confirmation at G1; §16.4 item 11). The pooled point
  estimate is then formed over the defined domains with the weights renormalized, exactly as in
  a replicate (§10.6's formula without the undefined domain, for example (9·ρ_TS + 9·ρ_TAB)/18
  without audio). *Why:* the replicates are formed that way (Q6), and a constant d within a
  domain is constant in every replicate too, so the CI is already a two-domain CI; a point
  estimate built differently from its own CI would not be a point of that distribution. The
  undefined domain counts toward neither "≥ 2 of 3" clause. With no defined domain at all, the
  pooled estimate is undefined and H1 is *not supported*.

### H2 — Phase-boundary sign prediction (confirmatory)

- **Quantitative prediction.** Within-domain **balanced** sign accuracy ≥ 0.75 (chance 0.5),
  computed only over sign-resolvable cells (benefit CI excluding 0), in each domain with ≥ 6
  resolvable cells. Balanced-within-domain scoring is mandatory: tabular benefit is plausibly
  uniformly negative (2609.25541), and a constant "negative" guess must earn zero credit
  (review 1 §4.2).
- **Falsification.** Balanced accuracy's 95% CI includes 0.5 in ≥ 2 domains with enough
  resolvable cells; **or** < 12 of 24 cells are sign-resolvable, in which case H2 is declared
  *underpowered* (reported as such, never spun as support).

**The H2 glosses, verbatim, in RQ's order.** Six sit on H2 in RQ §4, two on its Mechanism
bullet and four on its Falsification bullet. Three more were appended at the end of RQ, which
keeps the line numbers other documents cite stable (99 §6.5 line 32). Read in order, they
first set θ\*'s units and rule, then the cell count after a drop, then the user's G1 decisions,
then the outcome-blind trigger and its authorship, and last the user's closure answers Q1 and
Q3. "Above" in a gloss means earlier in this sequence, as it does in RQ.

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** the threshold θ\* on "the
> unstable-mode count" is expressed as the **fraction of unstable pairs**
> (`frac_unstable`, the pre-listed secondary "fraction μ > 1"). A cell is predicted
> positive iff its fraction exceeds θ\*.
> - *Why a fraction.* Raw pair counts differ across cells by orders of magnitude (N from
>   tens of tabular features to 3,072 CIFAR coordinates), so a CIFAR-unit count would
>   decide small-N domains in advance.
> - *What "the published home-regime boundary plus our CIFAR anchor cell" means.* The
>   paper's tabular phase boundary (Fig. 4, μ = 1) plus the P1 CIFAR smoke pair. That
>   pair is selected from a pre-listed predictor init-gain grid, the closest settings
>   with |U| = 0 and with |U| > 0.
> - *Two-stage calibration.* The rule is frozen at gate 1 and gives θ\* = 0 ("any
>   unstable mode"). The value is recorded at gate 3, before any grid run, only if the
>   smoke test passes.
> - The Quantitative prediction and Falsification below are unchanged.
>
> Record: `docs/architecture/07-mu-estimator.md` D13, §8 items 1, 5 and 7;
> `docs/architecture/04-evaluation.md` §7.3.

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of
> the same day. It **replaces the calibration** in the gloss above. The fraction units
> stand.
> - *The threshold.* θ\*_dom is the **median `frac_unstable` of the domain's primary
>   cells**, computed from μ alone (no outcome data) and frozen in the pre-registration
>   at gate 1:
>   - time series: 3 datasets × 3 backbones = 9 cells, median = the 5th value;
>   - audio: 2 × 3 = 6 cells, median = the mean of the 3rd and 4th values;
>   - tabular: 3 × 3 = 9 cells, median = the 5th value.
>
>   Each cell's value is the unrounded mean over the 64 predictor-init draws. θ\* is
>   never recomputed, including after a gate-3 swap or a dropped slot.
> - *The prediction.* A cell is predicted positive iff its fraction is **≥** θ\*_dom.
>   This replaces "exceeds" above. A saturated cell has a fraction of exactly 1.0, and if
>   more than half a domain saturates the median is 1.0, so "exceeds" would predict no
>   positive cell at all.
> - *What H2 now tests.* Within each domain: do the cells μ places in its upper half
>   benefit, and those in its lower half not? It is a relative, within-domain sign test
>   ("do higher-μ cells benefit more?"). It no longer tests the absolute μ = 1 boundary,
>   which every primary cell exceeds at the pre-registered init.
> - *Why the calibration was replaced (kept for the record).* Under θ\* = 0 every
>   primary cell was predicted positive, because at the pre-registered init every cell
>   has unstable modes. Such a constant classifier has balanced accuracy exactly 0.5, and
>   its bootstrap CI is the single point 0.5. So H2 failed in every domain where it could
>   be scored, and the outcome was fixed before any GPU run.
> - *The smoke pair* no longer sets θ\*. It stays as the μ-collapse sanity check. The
>   two-stage calibration in the gloss above is withdrawn.
> - The Quantitative prediction and Falsification below are unchanged, including the
>   absolute "< 12 of 24 cells".
>
> Record: `docs/architecture/07-mu-estimator.md` D13, §8 item 12;
> `docs/architecture/04-evaluation.md` §7.3.

> **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the cell count after a gate-3
> tabular drop. If gate 3 drops one tabular slot (§1 glosses), the grid has **21**
> cells, and the clause reads "< 12 of **21** cells are sign-resolvable → underpowered".
> The 12 is an absolute count and is unchanged. Each domain is still scored on its own
> cells, so the tabular domain has 6. "≥ 6 resolvable cells" then needs all 6 of them
> resolvable.
> - *Why the threshold is not rescaled.* Scaling 12/24 to 10.5/21 would change a
>   pre-registered number. Keeping 12 is the stricter choice.
> - *Scope of this gloss.* The drop rule and the 21-cell count follow from the user's
>   rulings of 2026-11-09 and 2026-11-18. Keeping 12 follows from experiment-design §1's
>   binding text, which lets the pilot change "never the count, domains, or thresholds".
>   The 2026-11-09 §1 gloss above records it the same way.
> - Record: `docs/architecture/04-evaluation.md` §7.1 and §7.3.

> **Gloss (gate-1 checkpoint, 2026-11-18, executor reading — for user confirmation at G1):** a correction
> of the gloss above and a statement of its status.
> - *The quote.* Its "Scope" bullet garbles experiment-design §1. It says that text "lets
>   the pilot change 'never the count, domains, or thresholds'". The binding text actually
>   reads: "the only thing the pilot may change is which named candidate fills a slot —
>   never the count, domains, or thresholds". The pilot may change *which candidate*
>   fills a slot, and never a threshold. The one exception to "never the count" is the
>   2026-11-09 slot-drop ruling.
> - *The status.* Keeping the absolute 12 after a drop ("< 12 of 21") is the executor's
>   derivation from that sentence. The user has not ruled on it, although the gloss
>   above carries the "user-approved" marker. It is therefore on the G1 checklist for
>   the user's confirmation. The alternative is to rescale the 12.
> - Record: `docs/architecture/99-redteam-report.md` §6.4 lines 46–47; ledger entry 4.

> **Gloss (G1 confirmation, 2026-11-18, user decision):** two decisions on H2's Falsification
> bullet, made by the user at the G1 checklist.
> - *The absolute 12 after a drop: confirmed.* After a gate-3 tabular drop the clause reads
>   "< 12 of 21 cells sign-resolvable → underpowered", and the 12 is not rescaled.
> - *A domain left one-sided by gate 3: excluded.* If a gate-3 drop, swap or SC choice leaves
>   a domain whose resolvable cells are all predicted the same class, that domain is **not
>   scored** and is reported as untestable after G3, exactly as a domain whose resolvable cells
>   are all one sign is excluded. It has no CI, so it counts toward neither side of "≥ 2
>   domains". Its resolvable cells still count toward the 12. θ\* is not recomputed. This
>   replaces the executor's earlier pin, "score as filed" (BA = 0.5, cannot pass, counts toward
>   falsification), which is recorded in `docs/architecture/04-evaluation.md` §7.3 as the
>   rejected alternative.
> - Record: `docs/architecture/04-evaluation.md` §7.3 and Flag 13;
>   `docs/architecture/99-redteam-report.md` §6.4 line 47 and §6.5 line 25; ledger entry 5.

> **Gloss (G1 checklist, 2026-11-18; user decision on the minimum, controller ruling on the trigger, executor statement of consequences):** three records on H2's Falsification
> bullet, each with its author. They qualify the G1 confirmation gloss above, which is left
> as written.
> 1. *The minimum (user decision).* H2 needs at least 2 scored domains. If fewer than 2
>    domains are scored after the edge rule and the one-sided exclusion, H2 is declared
>    **underpowered**: it is reported as underpowered, never as support. This mirrors "≥ 2
>    domains" in the falsification clause above, and it stops H2 passing on one scored
>    domain or on none.
> 2. *The trigger (controller ruling, interpreting the user's decision to exclude).* The
>    one-sided exclusion applies when the domain's **filed predictions over its post-G3
>    scored cells** are all one class (`h2_predicted_positive` all true or all false), which
>    gate 3 can see before any grid run. It does **not** apply when the predictions are
>    two-sided but the *resolvable* cells happen to carry one predicted class: that domain is
>    scored as filed (balanced accuracy 0.5, CI {0.5}, cannot pass, counts toward
>    falsification with ≥ 6 resolvable cells). Why: balanced accuracy is defined when the
>    predicted class is empty among resolvable cells, unlike the edge rule, and a trigger
>    that fires after outcomes could only remove a domain that would fail.
> 3. *The consequences (the executor's statement of what the edge rule implies; not user
>    decisions).* An excluded domain has no CI, so it counts toward neither side of "≥ 2
>    domains" in the falsification clause. Its resolvable cells still count toward the 12 of
>    "< 12 of 24 (or 21) cells are sign-resolvable". The gloss above lists these under the
>    user's decision. They are the executor's reading, and this gloss corrects the
>    authorship.
> - Record: `docs/architecture/04-evaluation.md` §7.3 items 2, 3 and 5 and Flag 13;
>   `docs/architecture/99-redteam-report.md` §6.5 lines 28 and 30.

> **Gloss (batch 4 review, 2026-11-18, executor):** item 2 of the G1 checklist gloss above
> (the trigger) **supersedes** the trigger wording of the G1 confirmation gloss before it,
> which wrote "a domain whose resolvable cells are all predicted the same class", that is,
> a trigger over the *resolvable* cells. The trigger is outcome-blind: the filed predictions over the post-G3 scored cells.
> Nothing else in the earlier gloss changes, and the user's decisions (exclusion, minimum
> of 2 scored domains) are as recorded.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q1):** **H2: what a "scored" domain is, and which verdict wins.** Reads "in each domain
> with ≥ 6 resolvable cells" and "in ≥ 2 domains with enough resolvable cells; or < 12 of 24
> cells are sign-resolvable".
> - A **scored** domain is one that is **not excluded and has ≥ 6 resolvable cells**.
>   "Enough resolvable cells" means the same, ≥ 6. The edge rule and the outcome-blind
>   one-sided exclusion (gloss above) are applied first.
> - The verdicts are checked in this order, and the first that applies is reported:
>   (1) **underpowered** if fewer than 12 (of 24, or 21) cells are resolvable, or fewer than
>   2 domains are scored; (2) **falsified** if the BA CI includes 0.5 (read under Q2) in at
>   least 2 scored domains; (3) **pass** if every scored domain has BA ≥ 0.75; (4)
>   otherwise **not supported**, which is reported as no support.
> - A cell without a complete seed set at analysis time is *not resolvable* and stays in
>   the 24 (or 21) denominator.
> - Why: read literally, a domain with 2 resolvable cells is "scored", and a null study
>   could pass 5–25% of the time. Under this reading the chance of a false pass is ≤ 2%
>   (the closure register's simulation). The price is that H2 will often be reported as
>   underpowered.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q3):** **H2: the interval that makes a cell's sign "resolvable".** Reads "sign-resolvable
> (benefit CI excluding 0)" and the ED statement of a 95% cluster bootstrap CI.
> - The two-stage cluster bootstrap stays exactly as specified, but it supplies only the
>   **standard error**. Per arm, the variance of the bootstrap arm means is rescaled by
>   n/(n − 1). The interval is Δ̂ ± t₀.₉₇₅,df · SE, with df from Welch–Satterthwaite on the
>   per-run means. "Excludes 0" is strict.
> - Why: with 3 P runs and 5 S runs the plain percentile interval is too narrow. A cell
>   whose true benefit is 0 was called resolvable about 14–16% of the time (register
>   simulation), against the intended 5%. The hybrid gives about 4%.
> - **Correction to the sentence at RQ:446 ("cells with true |benefit| ≲ 1 pt are
>   sign-unresolvable by design"):** under this interval the unresolvable band is wider than
>   1 pt. At a per-run SD of 1.5 pts, only about half of the cells with a true 3-pt benefit
>   resolve. H2's underpowered verdict is the honest outcome when benefits are small.
>   (`04-evaluation.md` §4 carries the same correction as body text.)

The Q2 gloss under H1 also reads H2's "CI includes 0.5".

**What is computed for H2** (summary; mechanics in §6.1 and §10.6):

1. **The predictor** (user decision, 2026-11-09): a cell is predicted positive iff its
   `frac_unstable` ≥ θ\*_dom, the median `frac_unstable` of its domain's primary cells,
   filed in §6.1 and never recomputed.
2. **Resolvable cells** (user decision, closure Q3): a cell is sign-resolvable iff the hybrid
   95% interval for Δ, Δ̂ ± t₀.₉₇₅,df · SE, excludes 0 strictly (§10.4). A cell without a
   complete seed set at analysis time is not resolvable and stays in the denominator (user
   decision, closure Q1).
3. **The edge rule** (spec, 04 §7.3): a domain whose resolvable cells are all one *true* sign
   has an undefined balanced accuracy and is excluded.
4. **The one-sided exclusion** (user decision at the G1 checklist to exclude; **controller
   ruling** on the trigger): a domain is excluded as *untestable after G3* iff its **filed
   predictions over its post-G3 grid cells** (all of its cells in the post-G3 grid, resolvable
   or not) are all one class. Gate 3 can see that before any grid run, and the G3 ledger entry
   records it. The batch-4 gloss above calls this set the "post-G3 scored cells"; 04 §7.3
   renamed it "post-G3 grid cells", so that "scored" keeps the single meaning rule 5 gives it.
   The set is the same. A domain whose filed predictions are two-sided but
   whose resolvable cells happen to carry one predicted class is **scored as filed**: balanced
   accuracy 0.5, CI {0.5}; it cannot pass, and with ≥ 6 resolvable cells it counts toward
   falsification. θ\* is never recomputed to rescue a domain.
5. **Scored domains** (user decision, closure Q1): a domain is *scored* iff it is not
   excluded (3 or 4) and has ≥ 6 resolvable cells.
6. **The verdict**, checked in this order, the first that applies being reported (user
   decisions: the minimum of 2 scored domains at the G1 checklist, the order in closure Q1):
   1. **underpowered** if fewer than 12 of the 24 (or 21) cells are resolvable, or fewer than
      2 domains are scored;
   2. **falsified** if the balanced-accuracy CI's lower bound is ≤ 0.5 in at least 2 scored
      domains (closure Q2);
   3. **pass** if every scored domain has balanced accuracy ≥ 0.75;
   4. otherwise **not supported**, reported as no support.
7. **After a gate-3 tabular drop** the clause reads "< 12 of **21**": the 12 is absolute
   (user decision at the G1 checklist, confirming the executor's derivation).
8. **What an excluded domain still counts toward** (executor statement of what the edge rule
   implies, not a user decision; the G1 checklist gloss above corrects the authorship): it
   has no CI, so it counts toward neither side of "≥ 2 domains"; its resolvable cells still
   count toward the 12.

*Why this many rules for one hypothesis.* Read literally, the H2 text lets a domain with two
resolvable cells count as "scored", and a null study could then pass 5–25% of the time; under
Q1's reading the closure register's simulation puts a false pass at ≤ 2% (the Q1 gloss). Each
rule above closes one such gap, and each was fixed before any benefit was measured. The price,
stated in the Q3 gloss and in §10.6's power statements, is that H2 will often be reported as
underpowered.

**What the filed predictions already imply for rule 4** (read from `predictions-v1.csv`
only, so it is outcome-blind; §6.1 gives the per-cell classes).

- *Tabular.* The only one-sided set that gate 3 can build is the pair {`adult`, `higgs`}, all
  six of whose cells are predicted positive. It arises only if both `helena` and `jannis`
  leave the grid, one as the L1 drop and the other replaced by `higgs` under the TAB ID rule.
  Every three-slot set, and every pair that keeps `helena`, `jannis` or `aloi`, is two-sided.
- *Audio.* Every choice is two-sided: `sc35`, `sc35b` and `sc35c` each have b1 and b2
  predicted positive and b3 negative.
- *Time series.* `forda` and `pendigits` are each two-sided on their own, so any set that
  keeps either one is two-sided. Losing both would take two G2 download or parse failures, and
  every time-series row is already downloaded and hash-pinned (§18).

### H3 — Factorization and the backbone-dependence mechanism (secondary)

- **Quantitative prediction.** (a) In the pre-registered variance decomposition of the
  benefit grid (backbone main + dataset main + interaction, seed replicates as error),
  main effects jointly account for ≥ 60% of non-seed variance. (b) The predictor-side μ
  factor's backbone ordering matches the fitted backbone main-effect ordering (exact match of
  3 ranks; chance 1/6) in ≥ 2 of 3 domains.
- **Falsification.** Interaction variance share exceeds the combined main effects (an
  interaction-dominated grid): μ then fails *for a structural reason the theory itself
  predicts* — the most informative possible negative (review 1 §4.6). Or backbone-ordering
  mismatch in ≥ 2 domains while H1 holds (μ predicts, but not through its claimed
  factorization).

μ's predictor-side ordering for (b) is the filed T_b (§7). The Q5 gloss reads H3 and H4:

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q5):** **H3 and H4: when a link fails, and how H3 is estimated.** Reads H4's "L1 fails in
> a domain (ρ < 0.4 or CI includes 0)", its mediation inequality, and H3's decomposition.
> - **L2 fails** iff ρ(trajectory, d) < 0.4 or its CI's lower bound ≤ 0 (the mirror of L1).
>   **L1** is checked for failure first, and holds iff ρ ≥ 0.7 and it has not failed;
>   otherwise it is "indeterminate".
> - The **mediation inequality** is reported as *uninformative* in a domain where
>   |ρ(μ, d)| < 0.1, because it then holds automatically. "μ consistently beats the
>   trajectory" means it does so in every informative domain, with at least 2 informative
>   domains. Sign agreement is reported alongside.
> - **"Anchor OK"** means both anchor cells' early-rank-slope CIs lie above 0. If the
>   ladder drops `b3`, the one remaining cell decides.
> - **H3** uses the expected-mean-squares random-effects estimator: σ²_B = (MS_B −
>   MS_BC)/n_D, σ²_D = (MS_D − MS_BC)/n_B, σ²_BC = MS_BC − v̄, with v̄ the mean within-cell
>   seed variance of d. A negative component is set to 0 and reported. Shares are over
>   σ²_B + σ²_D + σ²_BC. If all three are ≤ 0, H3 is "not estimable". Inference is
>   conditional on the grid's 8 (or 7) datasets.
> - **H3b** is a match iff the descending order of T_b equals the descending order of α̂_b.
>   Exact float ties count as a mismatch. "While H1 holds" means H1's pass verdict.
> - Why: without these, several H3 and H4 verdicts cannot be computed from the frozen
>   outputs, and L2's "mechanism-level null" could not be reached.

**What is computed for H3** (summary; user decision, closure Q5; 04 §7.4):

- **(a)** The expected-mean-squares random-effects estimator: σ²_B = (MS_B − MS_BC)/n_D,
  σ²_D = (MS_D − MS_BC)/n_B, σ²_BC = MS_BC − v̄, with v̄ the mean within-cell seed variance of
  d. A negative component is set to 0 and reported. The main-effect share is
  (σ²_B + σ²_D)/(σ²_B + σ²_D + σ²_BC); it passes at ≥ 0.60, and the falsifying
  "interaction-dominated grid" is σ²_BC > σ²_B + σ²_D. If all three components are ≤ 0, H3 is
  "not estimable". Inference is conditional on the grid's 8 (or 7) datasets.
- **(b)** Per domain, a match iff the descending order of T_b equals the descending order of
  the fitted backbone effects α̂_b; an exact float tie counts as a mismatch. "While H1 holds"
  in the falsification clause means H1's **pass** verdict.

### H4 — The three-link mediator chain (secondary, localizing)

- **Quantitative prediction.** L1: within-domain ρ(μ, realized early-rank slope) ≥ +0.7 in
  all 3 domains — this is the theory's own validated claim transported, and should be the
  *easiest* link. Mediation: in each domain, |ρ(trajectory, d)| ≥ |ρ(μ, d)| − 0.1 (μ should
  not beat the realized dynamics it claims to summarize).
- **Falsification (localizing, not global).** L1 fails in a domain (ρ < 0.4 or CI includes
  0) → **the theory itself does not transport there** (link-1 scoping null — a result about
  2610.02344's domain of validity, publishable on its own). L1 holds and L2 fails → **early
  collapse is not the bottleneck for transplant benefit** (the mechanism-level null three
  repo-cited papers name as open). μ consistently beating the realized trajectory by > 0.1
  would contradict the mediation account itself — flagged exploratory and reported.

The trajectory summary is the centred early-rank slope over epochs 0–5 (§10.5). The Q5 gloss
copied under H3 reads H4 as well.

**What is computed for H4** (summary; user decision, closure Q5; 04 §7.5):

- **L1, per domain**, failure checked first: L1 **fails** iff ρ(μ, slope) < 0.4 or its CI's
  lower bound is ≤ 0; it **holds** iff ρ ≥ 0.7 and it has not failed; otherwise it is
  **indeterminate**.
- **L2, per domain**: L2 **fails** iff ρ(slope, d) < 0.4 or its CI's lower bound is ≤ 0, the
  mirror of L1. "L1 holds and L2 fails" is the mechanism-level null.
- **Mediation**: the inequality |ρ(trajectory, d)| ≥ |ρ(μ, d)| − 0.1 is reported as
  *uninformative* in a domain where |ρ(μ, d)| < 0.1, because it then holds automatically. "μ
  consistently beating the realized trajectory" means in every informative domain, with at
  least 2 informative domains. Sign agreement is reported alongside.
- **"Anchor OK"** (05 §8.1) means both anchor cells' early-rank-slope CIs lie above 0; if the
  ladder drops `b3`, the remaining cell decides. Each anchor cell's CI resamples its Arm P
  seeds from its own stream, `analysis_id` 9 (§10.6).
- **An undefined Spearman**: as for H1. Inside a replicate it is dropped, and the percentile is
  taken over the replicates in which the correlation is defined, with the number dropped
  reported (04 §7.5; how the Q6 rule carries to H4's unweighted per-domain CIs is an executor
  reading for user confirmation at G1, §16.4). On the full data the domain is "undefined" and
  meets neither clause (controller ruling, 2026-11-18).

### H5 — Incremental value over trivial baselines (secondary)

- **Quantitative prediction.** μ's pooled within-domain rank correlation exceeds that of
  *each* control — dataset size, spectral-decay slope, intrinsic dimension (MST estimator),
  data-side-only μ, predictor-side-only μ, and the one-epoch diagnostic — by ≥ 0.10 (paired
  bootstrap, one-sided 90% CI above 0).
- **Falsification.** Any control ties or beats μ. Specifically: one-epoch-diagnostic parity
  kills the "before any training" headline — the paper then leads with the mediator chain and
  theory scoping (decision-memo change 8 already pre-commits this reframe), and reports
  honestly that collapse diagnostics, not the a-priori theory, carry the predictive power.

The controls' exact definitions are §8. The Q6 gloss reads the H5 clauses. The gloss after
it, a controller ruling (R-a) that reads the same answer, fixes two consequences the user did
not rule on; its header says "executor reading", and the third gloss corrects that label
without editing it:

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q6):** **H5: how "μ beats every trivial control" is scored.** Reads "μ's pooled
> within-domain rank correlation exceeds that of *each* control … by ≥ 0.10" and "any control
> ties or beats μ".
> - **Δρ = ρ_μ − |ρ_control|**, because a practitioner can flip a control's sign for free.
> - **Falsified** iff, for at least one control, the one-sided 90% CI's lower bound of Δρ
>   is ≤ 0 (μ is not shown to beat it). **Pass** iff, for every control, Δρ̂ ≥ 0.10 and the
>   lower bound is > 0. Otherwise **not supported**.
> - An **undefined Spearman** inside a bootstrap replicate drops that domain for both μ and
>   that control in that replicate (a paired drop), with the domain weights renormalized.
>   If it is undefined on the full data, the domain is dropped for that control only, with
>   disclosure. The same rule applies to H1 and H4.
> - Why: a strongly inverse control (ρ = −0.6) is a threat, not a weak predictor.

> **Gloss (pre-freeze closure, 2026-11-18, executor reading of the Q6 bundle (B21) — for user confirmation at G1):** the undefined-Spearman rule for H5
> (the gloss above, "an undefined Spearman …", stays as written). A full-data undefined
> Spearman for a (domain, control) pair drops that domain **for both μ and that control**
> in that comparison (paired, like the replicate rule), with disclosure. A bootstrap
> replicate in which **no** domain is defined for a comparison is discarded. The CI uses
> the remaining replicates, and the number discarded is reported. This will fire: the data-only
> control C4 is constant (1024) in every audio cell. Why a reading and not a user decision:
> the user chose the paired drop (B21) but not these two consequences. Record: controller
> ruling R-a, `.superpowers/sdd/2026-11-09-phase1-p0-mu-freeze/docs-batch5-fix-brief.md`.

> **Gloss (pre-freeze closure, 2026-11-18, correction to two glosses above):** two label fixes. Existing glosses are left as written.
> 1. *R-a.* The gloss above headed "executor reading of the Q6 bundle (B21)" records a
>    **controller ruling (reading of the user's Q6 bundle B21) — for user confirmation at
>    G1**. The content is unchanged.
> 2. *"post-G3 scored cells".* The batch-4 gloss that says the trigger is over "the post-G3
>    scored cells" means the **post-G3 grid cells**. "Scored" is the term of the Q1 gloss
>    (a domain that is not excluded and has ≥ 6 resolvable cells), which is a different
>    set. `04-evaluation.md` has used "post-G3 grid cells" since review r1.

The third gloss's item 2 concerns H2's one-sided trigger, and §5 H2 already uses its "post-G3
grid cells". The second gloss does **not** edit the first. The Q6 gloss's own sentence "if it
is undefined on the full data, the domain is dropped for that control only" stands as the user
wrote it;
the reading says what "dropped" means for the comparison of μ with that control, namely that
the domain leaves both sides of that one comparison, and that μ's comparisons with the other
controls keep it.

**What is computed for H5** (summary; user decision, closure Q6; 04 §7.5): for each control
c, Δρ_c = ρ_pooled(μ) − |ρ_pooled(c)|, from a paired cluster bootstrap. **Falsified** iff,
for at least one control, the one-sided 90% lower bound of Δρ_c (the 10th percentile of the
paired-bootstrap Δρ_c) is ≤ 0. **Pass** iff, for every control, Δρ̂_c ≥ 0.10 and the lower
bound is > 0. Otherwise **not supported**. The first two cannot both hold. §8 gives the
mechanics and the one fact P0 already fixes: the control C4 is constant within the audio
domain, so its Spearman there is undefined on the full data, and the audio domain is dropped
from the μ-versus-C4 comparison, for both μ and C4, with disclosure (controller ruling R-a,
2026-11-18, a reading of the user's Q6 bundle B21, glossed above; for user confirmation at
G1, §16.4). A bootstrap replicate in which no domain is defined for a comparison is discarded,
and the number discarded is reported (same ruling).

**A control with no defined domain on the full data** (executor reading, this document, fix
round 3 — for user confirmation at G1; §16.4 item 11). If a control is constant within every
domain, its comparison with μ has no point estimate and every replicate is discarded. That
comparison is then *undefined*: it meets neither the pass condition (Δρ̂_c ≥ 0.10 and a lower
bound > 0) nor the falsification condition (a lower bound ≤ 0), as the controller ruling for
H1 and H4 treats an undefined domain. H5 then cannot pass, because a pass needs every control.
It is falsified if another control falsifies it, and otherwise *not supported*, and the
scorecard discloses it. *Why spell it out:* without this sentence the verdict falls to "not
supported" by default, which is the same verdict, but a default is not a rule. Of the five
controls P0 fixes, none is in this state: C1, C2, C3 and C5 vary within every domain, and C4
within two (§8). C6 exists only after training.

---

## 6. H2's threshold θ\* and the smoke-pair rule (07 D13)

### 6.1 θ\*: the per-domain median, from μ alone

*Ruled by the user on 2026-11-09 at the second checkpoint (07 §8 item 12); the units were ruled
at the first checkpoint (07 §8 item 5).*

- **Units.** θ\* is a threshold on a cell's `frac_unstable`, the fraction of non-excluded
  (k, ℓ) pairs with μ > 1. A fraction is comparable across cells whose pair counts differ by
  orders of magnitude (within a domain N differs by up to 31×: time series 16–496
  coordinates, one value for audio, tens of tabular features. The CIFAR anchor does not
  enter θ\*, which is computed per domain from that domain's primary cells). A raw count is
  not comparable: the number of pairs is the number of valid data modes times the number of
  valid predictor modes, 96, 128 or 256 for B1, B2 and B3 (§7), so a count threshold would
  mostly sort cells by size. (Wording corrected in this round, closure register A52: the first
  version justified the units by the 3,072 CIFAR coordinates, which never enter θ\*.)
- **The rule.** θ\*_dom is the **median `frac_unstable` of the domain's primary cells**:

  | Domain | Primary datasets | Cells | Median |
  |---|---|---|---|
  | `ts` | `forda`, `elecdev`, `pendigits` | 9 | x₅ |
  | `audio` | `sc35`, `audiomnist` | 6 | (x₃ + x₄)/2, in float64 |
  | `tab` | `adult`, `helena`, `jannis` | 9 | x₅ |

  Each cell contributes its unrounded float64 64-draw mean. The pinned implementation is
  `float(np.median(np.asarray(fracs, dtype=np.float64)))`.
- **The prediction.** A cell of domain dom is predicted positive (benefit > 0) iff
  `frac_unstable >= theta_star[dom]`, on the unrounded values. Why `>=` and not `>`: a
  saturated cell has `frac_unstable` = 1.0 exactly, and if more than half a domain saturates
  the median is 1.0. A strict `>` would then predict no positive cell, which is a constant
  classifier with balanced accuracy exactly 0.5.
- **Which rows carry a prediction.** Every row of domain `ts`, `audio` or `tab`, alternates
  included, so a gate-3 swap target already has its H2 prediction on file. Rows of domain
  `anchor` carry none (JSON null).
- **Frozen here, never recomputed.** Not after G2, not after a gate-3 swap, SC choice or
  tabular drop. Recomputing after gate 3 would make θ\* depend on a later choice, a second
  forking path. A domain's grid cells therefore need not split evenly around θ\* after gate 3.
- **A domain made one-sided by gate 3 is excluded, not scored.** *Who decided:* exclusion is
  the user's G1 decision (§16.1 item 3; gate-ledger Entry 5; 99 §6.5 line 25); the trigger
  is a **controller ruling** interpreting it (99 §6.5 line 28; 04 §7.3 items 2 and 5; the G1
  checklist gloss in §5). On the frozen 9 / 6 / 9 primary set, `>=` keeps both predicted
  classes non-empty unless every cell of a domain has the same value. A gate-3 drop, swap or
  SC choice can still leave a domain's grid cells all on one side of its frozen θ\*.
  - *The trigger, outcome-blind.* A domain is excluded iff its **filed predictions over its
    post-G3 grid cells** (all its cells in the post-G3 grid, resolvable or not;
    `h2_predicted_positive`) are all true or all false. Gate 3 sees that
    before any grid run, and the G3 ledger entry records it. The domain is then not scored
    (no balanced accuracy, no CI) and is reported as *untestable after G3*, worded like the
    edge rule. θ\* is not recomputed to rescue it.
  - *Not a trigger: one-sidedness among the resolvable cells only.* If the filed predictions
    are two-sided but the cells that turn out resolvable all carry one predicted class, the
    domain is **scored as filed**: balanced accuracy 0.5, CI {0.5}. It cannot pass, and with
    ≥ 6 resolvable cells it counts toward falsification.
  - *Why the two cases differ.* The two rules are not symmetric. In the edge rule a *true*
    class is empty, so balanced accuracy is undefined. An empty *predicted* class leaves it
    defined at 0.5, and a constant prediction carries no evidence about μ's ordering. A
    trigger that fired after the outcomes were seen could only ever remove a domain that
    would fail, which would be a one-directional rescue (99 §6.5 line 28).
  - *Correction, recorded.* The first wording of this rule (the G1 confirmation gloss, ledger
    Entry 5 and the first version of 99 §6.5 line 25, and fix round 1 of this document) put
    the trigger on the *resolvable* cells. The later glosses copied in §5 correct it, and
    Entry 6 carries a "Correction of Entry 5" (§16.4).
  - *What the filed predictions imply.* The only one-sided post-G3 set that gate 3 can build
    is the tabular pair {`adult`, `higgs`} (§5, after H2's summary).
- **Outcome-blind.** The rule reads `frac_unstable` only: no benefit, accuracy, timing or
  resolvability. All 9 / 6 / 9 cells enter the median.
- **What H2 tests under this rule.** Within each domain: do the cells μ places in its upper
  half benefit, and those in its lower half not? It is a relative, within-domain sign test. It
  does not test the absolute μ = 1 boundary, which every primary cell exceeds at the D6 init.

**The filed values** (`theta_star_domain` and `h2_predicted_positive` of
`prereg/predictions-v1.csv`, written at P0 by `uv run --frozen python -I -m jepa_mu.mu.predict
--data-root data --out prereg/mu-v1`, computed by `aggregate.h2_theta_star`; every row of a
domain carries the same θ\*). θ\* is the median of the **unrounded** float64 64-draw means,
computed in process before any value is rounded for output (RQ H2 gloss: "the unrounded mean
over the 64 predictor-init draws"). The CSV and the cell JSONs print 12 significant digits, so
a reader who takes the median of the printed values can differ in the 12th digit: for audio
that gives 0.9992267688115, which prints as …811, against the filed 0.999226768812.

| Domain | θ\*_dom (`%.12g`) | Primary cells predicted positive / negative | Primary cell equal to θ\* |
|---|---|---|---|
| `ts` | **0.984649658203** | 5 / 4 | `pendigits__b2` (the 5th of 9), predicted positive |
| `audio` | **0.999226768812** | 3 / 3 | none: the mean of the 3rd and 4th values lies strictly between them |
| `tab` | **0.874209933811** | 5 / 4 | `jannis__b3` (the 5th of 9), predicted positive |

*Why 5 / 4 and 3 / 3.* With 9 distinct values the median is one of them, and `>=` puts that
cell on the positive side, so 5 are positive and 4 negative. With 6 values the median falls
strictly between the 3rd and 4th, so the split is exactly 3 / 3. The tie at the median is
therefore built into the rule, not a coincidence of the data.

The per-cell classes of the **primary** cells:

| Domain | Predicted positive | Predicted negative |
|---|---|---|
| `ts` | `elecdev` b1, b2, b3; `forda__b2`; `pendigits__b2` | `forda` b1, b3; `pendigits` b1, b3 |
| `audio` | `audiomnist__b2`; `sc35` b1, b2 | `audiomnist` b1, b3; `sc35__b3` |
| `tab` | `adult` b1, b2, b3; `jannis` b2, b3 | `helena` b1, b2, b3; `jannis__b1` |

And of the **alternates**, filed so that a gate-3 swap needs no new prediction:

| Domain | Predicted positive | Predicted negative |
|---|---|---|
| `ts` | `twopatterns` b1, b2, b3; `spokenarabicdigits` b1, b2, b3; `crop` b1, b2; `wafer__b2` | `starlightcurves` b1, b2, b3; `melbournepedestrian` b1, b2, b3; `crop__b3`; `wafer` b1, b3 |
| `audio` | `sc35b`, `sc35c`, `sc11`: b1, b2 each | `sc35b`, `sc35c`, `sc11`: b3 each |
| `tab` | `higgs` b1, b2, b3; `aloi__b2` | `aloi` b1, b3 |

Rows of domain `anchor` (the 3 anchor cells and the 17 smoke cells) carry an empty
`theta_star_domain` and `h2_predicted_positive`, as specified.

**Superseded, kept for the record: θ\* = 0, two stages.** 05 §4.2 item 4 still describes the
first checkpoint's rule: θ\* calibrated on the paper's tabular phase boundary (Fig. 4) plus the
smoke pair, giving θ\* = 0, recorded at gate 3 only if G2 passed. At the D6 init every primary
cell has `frac_unstable` > 0 (07 D13 proof), so that rule predicted "positive" in all 24
cells: balanced accuracy exactly 0.5 wherever H2 could be scored, a verdict fixed before any
GPU run. The user replaced it with the single-stage median rule above (07 D13, Flag 23,
Flag 29; 99 §6.4 lines 14, 20).

### 6.2 The smoke pair (G2's μ-collapse sanity check)

*Option B, ruled by the user on 2026-11-09 (07 §8 item 1).* The two G2 smoke runs on CIFAR-100
with B1 vary the **predictor init scale**, not the mask ratio. The pair no longer sets θ\*. It
checks that the code's μ separates a configuration that should collapse from one that should
not.

- **Why not the mask ratio.** On the anchor's data side max_k r_k ≥ 1 for any mask (the trace
  identity, 07 D13 proof), and B1's t_min ≥ 0.425552/0.166186 ≈ 2.561 > 1 at the D6 init, in
  every draw. The 0.425552 is the lowest pinned-stream p_tgt over the anchor and the seven mask
  settings, at context ratio 0.4 (the anchor's own is 0.42589; §4.3; 07 D13 proof step 4, Flag
  40), and 0.166186 is the largest s_max over B1's 64 draws (07 rounds it to 0.166, which
  would overstate the bound in its third digit). The filed worst-draw t_min is 2.5607 at
  context ratio 0.4 and 2.5627 at the anchor (recomputed from `t_modes_per_draw` in the cell
  files). So every draw of every mask-ratio setting has |U| ≥ L_valid = 96, and no zero
  setting can exist on that grid. |U| = 0 needs s_min ≥ p_tgt·r_max, which only a larger
  predictor init can give. (Fix round 1 of this document said 2.57; 07 and 04 §7.3 state
  2.56.)
- **The init-gain grid** (pre-listed; upstream's own tabular phase-grid scales ≥ 0.02,
  `MASTER_SCALES`): the anchor's data side exactly, and the D6 draws times g on both maps.

  | Slug | Gain g | Nominal std 0.02·g |
  |---|---|---|
  | `cifar100pis0002` | 1 | 0.02 (the D6 init) |
  | `cifar100pis0005` | 2.5 | 0.05 |
  | `cifar100pis0010` | 5 | 0.1 |
  | `cifar100pis0020` | 10 | 0.2 |
  | `cifar100pis0050` | 25 | 0.5 |
  | `cifar100pis0080` | 40 | 0.8 |
  | `cifar100pis0100` | 50 | 1.0 |
  | `cifar100pis0200` | 100 | 2.0 |
  | `cifar100pis0500` | 250 | 5.0 |
  | `cifar100pis1000` | 500 | 10.0 |

  The gain is the pinned value (all ten are exact binary floats); the std is a label.
- **Classification**, from each setting's filed per-draw counts: **zero** iff
  `unstable_count_max` == 0 (|U| = 0 in all 64 draws); **positive** iff
  `unstable_count_min` ≥ 1; **mixed** otherwise (filed, never selected).
- **Selection (Case 1).** `-mulo` = the zero setting with the **smallest** g; `-muhi` = the
  positive setting with the **largest** g. The ten gains are distinct, so no tie can occur.
- **Order checks**, asserted before the pair is written. Each holds for any data, so a
  failure means a bug: (1) g = 1 is positive; (2) every setting above `-mulo`'s g is zero and
  every setting below `-muhi`'s g is positive; (3) at most one setting lies strictly between
  the two, and it is mixed; (4) mean `mu_max` is strictly decreasing in g; (5) the ten rows
  have bit-identical `r_modes` and `p_tgt`.
- **Escalation at P0, before any GPU time.** If no setting is zero, or an order check fails,
  no pair is selected: `smoke_pair.json` records `"pair": null` and the reason
  (`"no_zero_setting"` or `"order_check_failed:<n>"`), the ledger gets an entry, and the user
  decides before any GPU run. The rule is not loosened afterwards, and the grid is not
  extended after r_max has been seen.
- **What G2 then reads** (05 P1): the `-muhi` run shows rank growth and the `-mulo` run
  collapse-side behaviour in the mediator logs.
  - *The pass statistic* (user decision, 2026-11-18, closure Q8). G2 passes iff both smoke
    runs finish 75 epochs with finite losses, **and** `-muhi`'s early-rank slope (epochs 0–5)
    is greater than `-mulo`'s, **and** `-muhi`'s realized unstable count at epoch 5 is
    greater than `-mulo`'s.
  - *The escalation* (user decision, closure Q8). After 10 GPU-h of reserve spent on the
    smoke test, the user chooses between the fallback (as the pipeline trigger) and
    proceeding with G2 recorded as failed under the source paper's K.2 caveat.
  - *If P0 had filed no pair* (`"pair": null`), the user would have picked at G1 between
    running G2 without the smoke test, recorded as a gap, and the fallback (user decision,
    closure Q8; 05 P0). P0 did file a pair (below), so this branch is closed.
  - *Caveats* recorded in 07 D13: the predictor re-equilibrates during training (I.8), so
    collapse is not guaranteed even at |U| = 0; the init-time quantity is null on images
    (K.2); and each smoke run logs its own step-0 |U| from its one torch draw, and is never
    re-seeded on it.

**The mask-ratio grid (report-only).** Seven `enc_mask_scale` settings, context ratios 0.2,
0.3, 0.4, 0.5, 0.6, 0.7 and 0.85 (= the anchor), each with a full μ record and a replicate
mask stream `rng(12346)`. Its separation readout is filed in `smoke_pair.json`, and it never
selects a pair and never enters θ\*.

**The filed pair** (`prereg/mu-v1/smoke_pair.json`):

- **r_max = 1.89281629198**, the largest data-side ratio of the anchor.
- **Classes of the ten settings.** Positive: g = 1, 2.5 and 5 (`frac_unstable` 0.99959,
  0.42934 and 0.0055557; per-draw counts 225,678–225,718, 94,110–100,685 and 133–3,177). Zero:
  every g ≥ 10 (|U| = 0 in all 64 draws). No setting is mixed.
- **`pair`**: `-mulo` = `cifar100pis0020` (g = 10, nominal std 0.2) and `-muhi` =
  `cifar100pis0010` (g = 5, std 0.1). **`escalation` = null**: no escalation.
- **Cross-check against 07 D13's data-free table** "The pair as a function of r_max": r_max in
  [1, 2.8366] gives `-muhi` g = 5, `-mulo` g = 10 and no mixed setting, which is what P0 filed.
  The band edge nearest r_max is 2.8366 (2.88–2.90 after Flag 33's 1.6–2.2% shift), about 1.5
  times r_max, so the filed pair does not depend on the p_tgt correction.
- **The mask-grid readout** (report-only): `lo` = `cifar100ctx40`, `hi` = `cifar100ctx85`,
  mean difference 0.00201824 in `frac_unstable` with SE 7.44e-6, **`separated` = true**. The
  grid's `frac_unstable` spans 0.997572 (ctx40) to 0.999590 (ctx85): the mask ratio barely
  moves the init-time count, which is the reason, proved in advance, that G2 varies the init
  gain instead.

---

## 7. Predictions (05 §4.2 item 3)

**What is filed.** `prereg/predictions-v1.csv`, one line per (pool row × backbone), produced
by the frozen pipeline on CPU from train splits only (§4.4). Every row of §4.2 is filed,
including every alternate and both smoke grids, so no later swap can require a μ computation.
The primary statistic is `unstable_count`. `mu_max` and `frac_unstable` are the pre-listed
secondaries, reported and never promoted. Every other μ column is a control (§8), an audit or
a report-only readout.

**Its hash.**

```text
527a2e591cc18810545402918b1e2ab100c9f171f8bbe967c28bbce1b0d99337  prereg/predictions-v1.csv
```

It is `sha256sum prereg/predictions-v1.csv` of the file P0 wrote and committed (`19459bd`).
The same hash is the `../predictions-v1.csv` line of `prereg/mu-v1/OUTPUTS.sha256`, and P0's
full `verify` (a bitwise re-run of the pipeline) reproduced it (§18). The manifest (§19) must
list the same value.

**Its contents, inlined**, byte for byte: 78 lines (a header and 77 cells) × 31 columns. A test
(`test_predictions_inlined`) checks that the block below equals the file.

```csv
cell_id,dataset,backbone,domain,role,unstable_count,unstable_count_sd,unstable_count_min,unstable_count_max,unstable_count_eps_lo,unstable_count_eps_hi,mu_max,frac_unstable,data_side_only,pred_side_only,pred_factor_scalar,c1_log_size,c2_spectral_slope,c3_mst_id,n_modes,n_excluded,decoupling_residual,mu_subsample_sha256,mask_moments_sha256,frac_unstable_eq,unstable_count_eq,mu_max_eq,pred_init_gain,theta_star_domain,h2_predicted_positive,c3_mst_slope
adult__b1,adult,b1,tab,primary,7731.765625,1.56865973346,7729,7735,7731.765625,7731.765625,65.639531807,0.982185673908,81,96,8.87983741426,4.54613532143,-1.74631795421,7.29181961932,7872,9024,0.16147438597,08673eddcc240735eed5094193509292ad9d36969838598b9e0d2fe67d897442,be1e97fd519dc2204cdbe2573136dd5af7e2215dca55aa838a567c7d743eaa4a,0.561174098069,4417.5625,10.2601491691,1,0.874209933811,true,0.862860019555
adult__b2,adult,b2,tab,primary,10388.34375,1.33719330596,10384,10391,10388.34375,10388.34375,445358.46978,0.989743116425,81,128,27.0868267037,4.54613532143,-1.74631795421,7.29181961932,10496,768,0.16147438597,08673eddcc240735eed5094193509292ad9d36969838598b9e0d2fe67d897442,be1e97fd519dc2204cdbe2573136dd5af7e2215dca55aa838a567c7d743eaa4a,0.714845238662,7503.015625,58355.1358994,1,0.874209933811,true,0.862860019555
adult__b3,adult,b3,tab,primary,20602.890625,1.9773497691,20599,20607,20602.890625,20602.890625,1915997.26989,0.981463920779,81,256,13.416195077,4.54613532143,-1.74631795421,7.29181961932,20992,1536,0.16147438597,08673eddcc240735eed5094193509292ad9d36969838598b9e0d2fe67d897442,be1e97fd519dc2204cdbe2573136dd5af7e2215dca55aa838a567c7d743eaa4a,0.716205131717,15034.578125,497625.518623,1,0.874209933811,true,0.862860019555
aloi__b1,aloi,b1,tab,alternate,10311.1875,35.2463983089,10244,10410,10311.203125,10311.171875,71.8561633659,0.839126586914,128,96,8.87983741426,4.89075625192,-1.25276967906,7.49737613741,12288,12288,0.0363552241697,2a902b5e169db39f32a2771b5e36526aff8832ca2115ec1aabc9285b80b208bc,14fd7d1d266169f2a2c0aa169c1d2099ad0b739d148746f45311783a0a117a84,0.242669423421,2981.921875,11.2318740637,1,0.874209933811,false,0.866620003896
aloi__b2,aloi,b2,tab,alternate,15278.328125,26.2333606117,15224,15337,15278.328125,15278.328125,487537.769998,0.932515144348,128,128,27.0868267037,4.89075625192,-1.25276967906,7.49737613741,16384,0,0.0363552241697,2a902b5e169db39f32a2771b5e36526aff8832ca2115ec1aabc9285b80b208bc,14fd7d1d266169f2a2c0aa169c1d2099ad0b739d148746f45311783a0a117a84,0.468048095703,7668.5,63881.872143,1,0.874209933811,true,0.866620003896
aloi__b3,aloi,b3,tab,alternate,25905.28125,35.9128583997,25845,26006,25905.3125,25905.28125,2097458.78808,0.790566444397,128,256,13.416195077,4.89075625192,-1.25276967906,7.49737613741,32768,0,0.0363552241697,2a902b5e169db39f32a2771b5e36526aff8832ca2115ec1aabc9285b80b208bc,14fd7d1d266169f2a2c0aa169c1d2099ad0b739d148746f45311783a0a117a84,0.46825504303,15343.78125,544754.960568,1,0.874209933811,false,0.866620003896
audiomnist__b1,audiomnist,b1,audio,primary,98201.921875,2.18163275653,98198,98208,98201.921875,98201.921875,63.2033652008,0.998961607615,1024,96,8.87983741426,4.30102999566,-1.46064485986,8.9746738668,98304,98304,0.305883638052,6da7e62c550df608bd7c114a9ab0ca371474935e9d472c03489c37581050ff00,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.525872548421,51695.375,9.87935070676,1,0.999226768812,false,0.888575338242
audiomnist__b2,audiomnist,b2,audio,primary,131005.40625,1.39998604904,131002,131009,131005.40625,131005.40625,428829.292895,0.999491930008,1024,128,27.0868267037,4.30102999566,-1.46064485986,8.9746738668,131072,0,0.305883638052,6da7e62c550df608bd7c114a9ab0ca371474935e9d472c03489c37581050ff00,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.69632434845,91268.625,56189.3246958,1,0.999226768812,true,0.888575338242
audiomnist__b3,audiomnist,b3,audio,primary,261599.96875,6.3343526455,261581,261614,261599.96875,261599.96875,1844886.33357,0.997924685478,1024,256,13.416195077,4.30102999566,-1.46064485986,8.9746738668,262144,0,0.305883638052,6da7e62c550df608bd7c114a9ab0ca371474935e9d472c03489c37581050ff00,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.69743347168,182828,479156.485747,1,0.999226768812,false,0.888575338242
cifar100__b1,cifar100,b1,anchor,anchor,225699.421875,8.69411562405,225678,225718,225699.421875,225699.421875,58.9205901458,0.99958998492,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,1,,,0.951005285368
cifar100__b2,cifar100,b2,anchor,anchor,301039,2.11394181566,301034,301043,301039,301039,399771.039547,0.9999435321,2352,128,27.0868267037,4.65321251378,-1.32115442001,20.4103648221,301056,92160,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.623591987454,187736.109375,52381.8337909,1,,,0.951005285368
cifar100__b3,cifar100,b3,anchor,anchor,600134.59375,47.2882512992,600011,600220,600134.59375,600134.578125,1719873.47794,0.996715883008,2352,256,13.416195077,4.65321251378,-1.32115442001,20.4103648221,602112,184320,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.624032649864,375737.546875,446687.970217,1,,,0.951005285368
cifar100ctx20__b1,cifar100ctx20,b1,anchor,smoke,225361.84375,22.0498148731,225314,225423,225361.84375,225361.84375,116.442342297,0.998094900395,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.62319079303,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,3e61ba70c5ab32da553ee20359bef6f49a1982d52dac4ee712355c453157fad3,0.442886594742,100000.25,18.2011627547,1,,,0.951005285368
cifar100ctx30__b1,cifar100ctx30,b1,anchor,smoke,225318.453125,22.0155695528,225269,225378,225318.453125,225318.453125,153.830355488,0.997902729614,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.664718228964,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,65623dcdb69acc31f4ee1af1f53244fdca2d1ead4f071c82a77a64e35e4d40fd,0.441954805197,99789.859375,24.0453024358,1,,,0.951005285368
cifar100ctx40__b1,cifar100ctx40,b1,anchor,smoke,225243.71875,20.7443281028,225191,225301,225243.71875,225243.703125,107.379100137,0.997571741913,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.727035447237,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,32a22fac343b519f6eb603039eaa04b8a91139b3471a211fdfaf509995ef78fa,0.443254604902,100083.34375,16.7844826847,1,,,0.951005285368
cifar100ctx50__b1,cifar100ctx50,b1,anchor,smoke,225367.765625,16.4902833014,225330,225416,225367.765625,225367.765625,81.7374060788,0.99812112752,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.675410256393,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,84a5d93d1acd4c478338f80a03c833d3169e6db7607305460dacdd5976bc6ab4,0.445187523251,100519.78125,12.7764162232,1,,,0.951005285368
cifar100ctx60__b1,cifar100ctx60,b1,anchor,smoke,225449.546875,12.9396793907,225420,225488,225449.546875,225449.546875,75.4024082425,0.998483324808,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.674229533131,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,0114304b63adaacc7115ca0ac39dd1f894af29b313c3d646b9009f3a657f1a48,0.444577171689,100381.96875,11.7861894346,1,,,0.951005285368
cifar100ctx70__b1,cifar100ctx70,b1,anchor,smoke,221079.59375,7.21699112771,221066,221098,221079.609375,221079.59375,55.366339888,0.999527966535,2304,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,221184,368640,0.469578956677,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,a37e869bd7af3081583ecaf6712ca5947b0d3a82fbbee28ae88d5d22fb30aa22,0.425257294266,94060.109375,8.65434122638,1,,,0.951005285368
cifar100ctx85__b1,cifar100ctx85,b1,anchor,smoke,225699.421875,8.69411562405,225678,225718,225699.421875,225699.421875,58.9205901458,0.99958998492,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,1,,,0.951005285368
cifar100pis0002__b1,cifar100pis0002,b1,anchor,smoke,225699.421875,8.69411562405,225678,225718,225699.421875,225699.421875,58.9205901458,0.99958998492,2352,96,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,1,,,0.951005285368
cifar100pis0005__b1,cifar100pis0005,b1,anchor,smoke,96941.40625,1430.15117993,94110,100685,96941.5,96941.328125,9.42729442333,0.429339419687,2352,41.921875,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,2.5,,,0.951005285368
cifar100pis0010__b1,cifar100pis0010,b1,anchor,smoke,1254.421875,638.276776874,133,3177,1254.421875,1254.390625,2.35682360583,0.00555565243676,2352,0.328125,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,5,,,0.951005285368
cifar100pis0020__b1,cifar100pis0020,b1,anchor,smoke,0,0,0,0,0,0,0.589205901458,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,10,,,0.951005285368
cifar100pis0050__b1,cifar100pis0050,b1,anchor,smoke,0,0,0,0,0,0,0.0942729442333,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,25,,,0.951005285368
cifar100pis0080__b1,cifar100pis0080,b1,anchor,smoke,0,0,0,0,0,0,0.0368253688411,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,40,,,0.951005285368
cifar100pis0100__b1,cifar100pis0100,b1,anchor,smoke,0,0,0,0,0,0,0.0235682360583,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,50,,,0.951005285368
cifar100pis0200__b1,cifar100pis0200,b1,anchor,smoke,0,0,0,0,0,0,0.00589205901458,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,100,,,0.951005285368
cifar100pis0500__b1,cifar100pis0500,b1,anchor,smoke,0,0,0,0,0,0,0.000942729442333,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,250,,,0.951005285368
cifar100pis1000__b1,cifar100pis1000,b1,anchor,smoke,0,0,0,0,0,0,0.000235682360583,0,2352,0,8.87983741426,4.65321251378,-1.32115442001,20.4103648221,225792,364032,0.474858117456,bdc90004a2ccd8fa5cfc62a83074b5a190faddc064eec2d8c5e860a4bd4f9ce6,56d36a4dcaf41f82bc2738f7fbeab0e5594a1aa5162f6d7de67348ed9d5aa1fb,0.417644543983,94300.796875,9.20990792263,500,,,0.951005285368
crop__b1,crop,b1,ts,alternate,4377.25,2.57997093007,4371,4385,4377.25,4377.25,60.575818337,0.99122509058,46,96,8.87983741426,3.81157500587,-2.67798664,8.26928521172,4416,4416,0.277943487047,ddd6ec1ae9dfa69fc92baa9d1a83568cd635f53a1005ef841c15084730349346,6e147700947bf6a2b79f56b68428d91f0ad9c0352f407bc2faea526d8df7a6da,0.384691321332,1698.796875,9.46863749738,1,0.984649658203,true,0.87907056361
crop__b2,crop,b2,ts,alternate,5881.484375,0.935283838936,5880,5884,5881.484375,5881.484375,411001.617738,0.99889340608,46,128,27.0868267037,3.81157500587,-2.67798664,8.26928521172,5888,0,0.277943487047,ddd6ec1ae9dfa69fc92baa9d1a83568cd635f53a1005ef841c15084730349346,6e147700947bf6a2b79f56b68428d91f0ad9c0352f407bc2faea526d8df7a6da,0.595673934273,3507.328125,53853.3718014,1,0.984649658203,true,0.87907056361
crop__b3,crop,b3,ts,alternate,11238.59375,8.0888015761,11219,11255,11238.59375,11238.59375,1768189.06777,0.954364279042,46,256,13.416195077,3.81157500587,-2.67798664,8.26928521172,11776,0,0.277943487047,ddd6ec1ae9dfa69fc92baa9d1a83568cd635f53a1005ef841c15084730349346,6e147700947bf6a2b79f56b68428d91f0ad9c0352f407bc2faea526d8df7a6da,0.5965164848,7024.578125,459236.563487,1,0.984649658203,false,0.87907056361
elecdev__b1,elecdev,b1,ts,primary,9216,0,9216,9216,9216,9216,42.1231849008,1,96,96,8.87983741426,3.90487776696,-0.635007022565,7.86826336497,9216,9216,0.215327437077,2e41d69dbeae83d905f02802e1d5c1c52cd79af2208be7441c71b8bc0e0f4a1e,a085e12ae689103911a7ecbba167bd9c96230bd0f4f242b8eaba7b79761aeb3e,0.624013264974,5750.90625,6.58429682026,1,0.984649658203,true,0.872907151983
elecdev__b2,elecdev,b2,ts,primary,12288,0,12288,12288,12288,12288,285802.11731,1,96,128,27.0868267037,3.90487776696,-0.635007022565,7.86826336497,12288,0,0.215327437077,2e41d69dbeae83d905f02802e1d5c1c52cd79af2208be7441c71b8bc0e0f4a1e,a085e12ae689103911a7ecbba167bd9c96230bd0f4f242b8eaba7b79761aeb3e,0.761015574137,9351.359375,37448.5330978,1,0.984649658203,true,0.872907151983
elecdev__b3,elecdev,b3,ts,primary,24576,0,24576,24576,24576,24576,1229562.50673,1,96,256,13.416195077,3.90487776696,-0.635007022565,7.86826336497,24576,0,0.215327437077,2e41d69dbeae83d905f02802e1d5c1c52cd79af2208be7441c71b8bc0e0f4a1e,a085e12ae689103911a7ecbba167bd9c96230bd0f4f242b8eaba7b79761aeb3e,0.762591679891,18741.453125,319343.711865,1,0.984649658203,true,0.872907151983
forda__b1,forda,b1,ts,primary,46714.0625,21.6129843786,46667,46775,46714.0625,46714.0625,59.7131221991,0.981058100218,496,96,8.87983741426,3.51067903103,-1.05953998109,20.7255318317,47616,47616,0.179788313222,3c09db78c529eb66486975fb8cda0013564ceb4b8e786ea9289de60116bb1386,26a3f766c42ec3622823c682fb3b35565199b3aa0b97b97c5c0d242a14a023a0,0.458136117587,21814.609375,9.33378901783,1,0.984649658203,false,0.951750333448
forda__b2,forda,b2,ts,primary,63029,13.688498822,63005,63059,63029,63029,405148.30006,0.992770287298,496,128,27.0868267037,3.51067903103,-1.05953998109,20.7255318317,63488,0,0.179788313222,3c09db78c529eb66486975fb8cda0013564ceb4b8e786ea9289de60116bb1386,26a3f766c42ec3622823c682fb3b35565199b3aa0b97b97c5c0d242a14a023a0,0.645328890893,40970.640625,53086.4140096,1,0.984649658203,true,0.951750333448
forda__b3,forda,b3,ts,primary,122650.625,38.5537368487,122561,122735,122650.625,122650.609375,1743007.23909,0.965935491746,496,256,13.416195077,3.51067903103,-1.05953998109,20.7255318317,126976,0,0.179788313222,3c09db78c529eb66486975fb8cda0013564ceb4b8e786ea9289de60116bb1386,26a3f766c42ec3622823c682fb3b35565199b3aa0b97b97c5c0d242a14a023a0,0.646309021981,82065.734375,452696.303354,1,0.984649658203,false,0.951750333448
helena__b1,helena,b1,tab,primary,1831.375,5.12195031214,1820,1842,1831.375,1831.375,71.0420083962,0.706548996914,21,96,8.87983741426,4.67155233728,-2.18604594499,8.55407943296,2592,2592,0.0426774655211,202e78b703d917f07037aa1a3db2733512d118180477cf888781375808c0dcfb,b038b9467cc29fe0bb62b57172edaea3316763ee9d98342467ed8fae67961c81,0.376832561728,976.75,11.1046130792,1,0.874209933811,false,0.883096713347
helena__b2,helena,b2,tab,primary,2869.359375,5.01051141196,2858,2879,2869.359375,2869.359375,482013.799892,0.830254448785,21,128,27.0868267037,4.67155233728,-2.18604594499,8.55407943296,3456,0,0.0426774655211,202e78b703d917f07037aa1a3db2733512d118180477cf888781375808c0dcfb,b038b9467cc29fe0bb62b57172edaea3316763ee9d98342467ed8fae67961c81,0.523139105903,1807.96875,63158.0686272,1,0.874209933811,false,0.883096713347
helena__b3,helena,b3,tab,primary,5131.640625,4.93826635667,5119,5143,5131.640625,5131.640625,2073693.86081,0.742424858941,21,256,13.416195077,4.67155233728,-2.18604594499,8.55407943296,6912,0,0.0426774655211,202e78b703d917f07037aa1a3db2733512d118180477cf888781375808c0dcfb,b038b9467cc29fe0bb62b57172edaea3316763ee9d98342467ed8fae67961c81,0.523435239439,3617.984375,538582.700073,1,0.874209933811,false,0.883096713347
higgs__b1,higgs,b1,tab,alternate,2649.671875,1.36993028449,2647,2653,2649.671875,2649.671875,60.8157882408,0.985741024926,28,96,8.87983741426,4.84878009444,-0.792569306456,14.0748930184,2688,2688,0.0310757951935,f2f71fdeef93f5ed7375903a5eb3a12653f728775f0672c0565e67a8784b5515,a55b25dab0b53dec3819c98f8293cc854e7eede5056c469160c7c48ac6f548f7,0.553879510789,1488.828125,9.50614731716,1,0.874209933811,true,0.928951502601
higgs__b2,higgs,b2,tab,alternate,3561.75,0.883883476483,3560,3564,3561.75,3561.75,412629.7925,0.993791852679,28,128,27.0868267037,4.84878009444,-0.792569306456,14.0748930184,3584,0,0.0310757951935,f2f71fdeef93f5ed7375903a5eb3a12653f728775f0672c0565e67a8784b5515,a55b25dab0b53dec3819c98f8293cc854e7eede5056c469160c7c48ac6f548f7,0.709202357701,2541.78125,54066.7108664,1,0.874209933811,true,0.928951502601
higgs__b3,higgs,b3,tab,alternate,6970.671875,2.12907467797,6966,6975,6970.671875,6970.671875,1775193.71372,0.972470964704,28,256,13.416195077,4.84878009444,-0.792569306456,14.0748930184,7168,0,0.0310757951935,f2f71fdeef93f5ed7375903a5eb3a12653f728775f0672c0565e67a8784b5515,a55b25dab0b53dec3819c98f8293cc854e7eede5056c469160c7c48ac6f548f7,0.710375104632,5091.96875,461055.820032,1,0.874209933811,true,0.928951502601
jannis__b1,jannis,b1,tab,primary,4454.671875,4.63699352861,4442,4466,4454.671875,4454.671875,65.3075959953,0.859311704282,49,96,8.87983741426,4.78022367305,-1.20905351323,20.7777560409,5184,5184,0.0313530996688,c642282bcdd03575233e9b5009f31ca2e9e89b04ce4ec63cad19bee0d62765f0,a4c989ce68a24cb4d58c63e6c5a828a06f634d1253d64b5a3498ae786bfe2497,0.503969545718,2612.578125,10.2082641107,1,0.874209933811,false,0.951871607404
jannis__b2,jannis,b2,tab,primary,6349.765625,5.20138859915,6338,6360,6349.765625,6349.765625,443106.314392,0.918658221209,49,128,27.0868267037,4.78022367305,-1.20905351323,20.7777560409,6912,0,0.0313530996688,c642282bcdd03575233e9b5009f31ca2e9e89b04ce4ec63cad19bee0d62765f0,a4c989ce68a24cb4d58c63e6c5a828a06f634d1253d64b5a3498ae786bfe2497,0.645815248843,4463.875,58060.0369114,1,0.874209933811,true,0.951871607404
jannis__b3,jannis,b3,tab,primary,12085.078125,4.61757744758,12075,12100,12085.078125,12085.078125,1906308.16804,0.874209933811,49,256,13.416195077,4.78022367305,-1.20905351323,20.7777560409,13824,0,0.0313530996688,c642282bcdd03575233e9b5009f31ca2e9e89b04ce4ec63cad19bee0d62765f0,a4c989ce68a24cb4d58c63e6c5a828a06f634d1253d64b5a3498ae786bfe2497,0.646835892289,8941.859375,495109.051398,1,0.874209933811,true,0.951871607404
melbournepedestrian__b1,melbournepedestrian,b1,ts,alternate,2082.890625,3.00061028949,2077,2091,2082.890625,2082.890625,66.8132375409,0.904032389323,24,96,8.87983741426,3.03140846425,-1.98238185155,6.64237872461,2304,2304,0.25195000835,d53503115e3faf3cf2e1a8ae859cc95cc3767d1238cbb94e11899a7bf7356585,a085e12ae689103911a7ecbba167bd9c96230bd0f4f242b8eaba7b79761aeb3e,0.35637749566,821.09375,10.4436117195,1,0.984649658203,false,0.849451523097
melbournepedestrian__b2,melbournepedestrian,b2,ts,alternate,2925.46875,2.77808809031,2920,2934,2925.46875,2925.46875,453321.960305,0.952301025391,24,128,27.0868267037,3.03140846425,-1.98238185155,6.64237872461,3072,0,0.25195000835,d53503115e3faf3cf2e1a8ae859cc95cc3767d1238cbb94e11899a7bf7356585,a085e12ae689103911a7ecbba167bd9c96230bd0f4f242b8eaba7b79761aeb3e,0.558949788411,1717.09375,59398.5887656,1,0.984649658203,false,0.849451523097
melbournepedestrian__b3,melbournepedestrian,b3,ts,alternate,5485.53125,3.83637503869,5478,5497,5485.546875,5485.53125,1950257.37077,0.892827351888,24,256,13.416195077,3.03140846425,-1.98238185155,6.64237872461,6144,0,0.25195000835,d53503115e3faf3cf2e1a8ae859cc95cc3767d1238cbb94e11899a7bf7356585,a085e12ae689103911a7ecbba167bd9c96230bd0f4f242b8eaba7b79761aeb3e,0.559443155924,3437.21875,506523.600441,1,0.984649658203,false,0.849451523097
pendigits__b1,pendigits,b1,ts,primary,1470.1875,2.66267605052,1465,1477,1470.1875,1470.1875,48.727505691,0.957153320312,16,96,8.87983741426,3.82898195401,-2.07371082848,4.13227576044,1536,1536,0.35991827679,57a95c3eeac4eac031e0fbf5e428cde601377f8f9531ef063ece529e0331aa7b,a72ce621672672391fcc391634db40f09d5c3bdc22304f0fe6e656fa23670ffd,0.387115478516,594.609375,7.61662161908,1,0.984649658203,false,0.758002597607
pendigits__b2,pendigits,b2,ts,primary,2016.5625,1.23585749583,2014,2019,2016.5625,2016.5625,330611.85498,0.984649658203,16,128,27.0868267037,3.82898195401,-2.07371082848,4.13227576044,2048,0,0.35991827679,57a95c3eeac4eac031e0fbf5e428cde601377f8f9531ef063ece529e0331aa7b,a72ce621672672391fcc391634db40f09d5c3bdc22304f0fe6e656fa23670ffd,0.589302062988,1206.890625,43319.9344717,1,0.984649658203,true,0.758002597607
pendigits__b3,pendigits,b3,ts,primary,3734.078125,3.31805989765,3728,3741,3734.09375,3734.078125,1422340.55153,0.911640167236,16,256,13.416195077,3.82898195401,-2.07371082848,4.13227576044,4096,0,0.35991827679,57a95c3eeac4eac031e0fbf5e428cde601377f8f9531ef063ece529e0331aa7b,a72ce621672672391fcc391634db40f09d5c3bdc22304f0fe6e656fa23670ffd,0.590320587158,2417.953125,369412.298094,1,0.984649658203,false,0.758002597607
sc11__b1,sc11,b1,audio,alternate,98299,1.01550480058,98297,98301,98299,98299,61.4114198804,0.99994913737,1024,96,8.87983741426,4.92861601652,-1.54600065598,14.4166456708,98304,98304,0.264502283427,1dd0983c294e6952df3ec83a91edab31930e4279dad15874cb2034c88c984559,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.547068119049,53778.984375,9.59925080684,1,0.999226768812,true,0.930635737131
sc11__b2,sc11,b2,audio,alternate,131072,0,131072,131072,131072,131072,416671.100966,1,1024,128,27.0868267037,4.92861601652,-1.54600065598,14.4166456708,131072,0,0.264502283427,1dd0983c294e6952df3ec83a91edab31930e4279dad15874cb2034c88c984559,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.710643410683,93145.453125,54596.2418414,1,0.999226768812,true,0.930635737131
sc11__b3,sc11,b3,audio,alternate,261797.90625,9.43351530117,261771,261816,261797.90625,261797.90625,1792580.01377,0.998679757118,1024,256,13.416195077,4.92861601652,-1.54600065598,14.4166456708,262144,0,0.264502283427,1dd0983c294e6952df3ec83a91edab31930e4279dad15874cb2034c88c984559,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.711883664131,186616.03125,465571.414452,1,0.999226768812,false,0.930635737131
sc35__b1,sc35,b1,audio,primary,98299,1.01550480058,98297,98301,98299,98299,61.4114198804,0.99994913737,1024,96,8.87983741426,4.92861601652,-1.54600065598,14.4166456708,98304,98304,0.264502283427,1dd0983c294e6952df3ec83a91edab31930e4279dad15874cb2034c88c984559,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.547068119049,53778.984375,9.59925080684,1,0.999226768812,true,0.930635737131
sc35__b2,sc35,b2,audio,primary,131072,0,131072,131072,131072,131072,416671.100966,1,1024,128,27.0868267037,4.92861601652,-1.54600065598,14.4166456708,131072,0,0.264502283427,1dd0983c294e6952df3ec83a91edab31930e4279dad15874cb2034c88c984559,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.710643410683,93145.453125,54596.2418414,1,0.999226768812,true,0.930635737131
sc35__b3,sc35,b3,audio,primary,261797.90625,9.43351530117,261771,261816,261797.90625,261797.90625,1792580.01377,0.998679757118,1024,256,13.416195077,4.92861601652,-1.54600065598,14.4166456708,262144,0,0.264502283427,1dd0983c294e6952df3ec83a91edab31930e4279dad15874cb2034c88c984559,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.711883664131,186616.03125,465571.414452,1,0.999226768812,false,0.930635737131
sc35b__b1,sc35b,b1,audio,alternate,98298.890625,1.09140373344,98297,98301,98298.890625,98298.890625,61.4285395769,0.99994802475,1024,96,8.87983741426,4.62759113963,-1.54768649714,14.2306123153,98304,98304,0.26638222563,55dd9204a2b1d83f22ded0f4cd8772bf131495d6827998e464c409e9622788c7,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.54717652003,53789.640625,9.60192679546,1,0.999226768812,true,0.929728954887
sc35b__b2,sc35b,b2,audio,alternate,131072,0,131072,131072,131072,131072,416787.256606,1,1024,128,27.0868267037,4.62759113963,-1.54768649714,14.2306123153,131072,0,0.26638222563,55dd9204a2b1d83f22ded0f4cd8772bf131495d6827998e464c409e9622788c7,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.710690736771,93151.65625,54611.4616669,1,0.999226768812,true,0.929728954887
sc35b__b3,sc35b,b3,audio,alternate,261794.03125,8.72848918413,261770,261812,261794.03125,261794.03125,1793079.73233,0.998664975166,1024,256,13.416195077,4.62759113963,-1.54768649714,14.2306123153,262144,0,0.26638222563,55dd9204a2b1d83f22ded0f4cd8772bf131495d6827998e464c409e9622788c7,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.711982488632,186641.9375,465701.202061,1,0.999226768812,false,0.929728954887
sc35c__b1,sc35c,b1,audio,alternate,98300.96875,1.13149168689,98298,98303,98300.96875,98300.96875,61.4020378158,0.99996916453,1024,96,8.87983741426,4.32656114396,-1.5476683851,14.5354705238,98304,98304,0.26685315439,4d0b87bf152b68f4379a518fc3b66e63b0242c347e7cb08d36ad6bdb2edff334,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.547063668569,53778.546875,9.59778429146,1,0.999226768812,true,0.931202777484
sc35c__b2,sc35c,b2,audio,alternate,131072,0,131072,131072,131072,131072,416607.44448,1,1024,128,27.0868267037,4.32656114396,-1.5476683851,14.5354705238,131072,0,0.26685315439,4d0b87bf152b68f4379a518fc3b66e63b0242c347e7cb08d36ad6bdb2edff334,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.710630774498,93143.796875,54587.9009584,1,0.999226768812,true,0.931202777484
sc35c__b3,sc35c,b3,audio,alternate,261815.53125,9.64845964066,261788,261834,261815.546875,261815.53125,1792306.15426,0.998746991158,1024,256,13.416195077,4.32656114396,-1.5476683851,14.5354705238,262144,0,0.26685315439,4d0b87bf152b68f4379a518fc3b66e63b0242c347e7cb08d36ad6bdb2edff334,67e2eb105a034f759f039fcb7ec2158e2f758f0915db68b9b17e04c2d80a4352,0.711883425713,186615.96875,465500.287272,1,0.999226768812,false,0.931202777484
spokenarabicdigits__b1,spokenarabicdigits,b1,ts,alternate,86166.859375,11.0054917932,86138,86198,86166.859375,86166.859375,54.4419278799,0.997301613137,900,96,8.87983741426,3.77371332528,-0.905889776956,15.3683075257,86400,143232,0.283984347626,a3843704b8d13f83fd8c4e65769e606174fb75b9de85e7c803ac594fc974df53,55a0155140486595b3a44731e1acab9246c13e1b9029eeacd83f00fefef07f32,0.545405996817,47123.078125,8.50984590725,1,0.984649658203,true,0.934931026183
spokenarabicdigits__b2,spokenarabicdigits,b2,ts,alternate,115129.96875,5.24990699322,115118,115142,115129.96875,115129.96875,369383.708643,0.999392089844,900,128,27.0868267037,3.77371332528,-0.905889776956,15.3683075257,115200,37888,0.283984347626,a3843704b8d13f83fd8c4e65769e606174fb75b9de85e7c803ac594fc974df53,55a0155140486595b3a44731e1acab9246c13e1b9029eeacd83f00fefef07f32,0.708097466363,81572.828125,48400.1944041,1,0.984649658203,true,0.934931026183
spokenarabicdigits__b3,spokenarabicdigits,b3,ts,alternate,228115.46875,28.982197526,228040,228177,228115.46875,228115.46875,1589142.7363,0.990084499783,900,256,13.416195077,3.77371332528,-0.905889776956,15.3683075257,230400,75776,0.283984347626,a3843704b8d13f83fd8c4e65769e606174fb75b9de85e7c803ac594fc974df53,55a0155140486595b3a44731e1acab9246c13e1b9029eeacd83f00fefef07f32,0.709366115994,163437.953125,412734.397249,1,0.984649658203,true,0.934931026183
starlightcurves__b1,starlightcurves,b1,ts,alternate,87636.359375,112.418771674,87423,87956,87636.359375,87636.34375,69.1445883293,0.891483147939,972,96,8.87983741426,2.95424250944,-4.12531221849,7.50433748549,98304,98304,0.132519734081,1541644a2b578b97945f4f7f3093d497f39475f8d40d85076351b36b629835e6,f1226ffe1e8887aea034bec9a2137cc87157798db6a4382bac4fb3caf55e375e,0.360666275024,35454.9375,10.8080263671,1,0.984649658203,false,0.86674373295
starlightcurves__b2,starlightcurves,b2,ts,alternate,123284.390625,86.8825747035,123129,123483,123284.421875,123284.375,469139.971053,0.940585255623,972,128,27.0868267037,2.95424250944,-4.12531221849,7.50433748549,131072,0,0.132519734081,1541644a2b578b97945f4f7f3093d497f39475f8d40d85076351b36b629835e6,f1226ffe1e8887aea034bec9a2137cc87157798db6a4382bac4fb3caf55e375e,0.556241750717,72907.71875,61471.2161648,1,0.984649658203,false,0.86674373295
starlightcurves__b3,starlightcurves,b3,ts,alternate,227401.796875,156.378864829,227054,227759,227401.84375,227401.75,2018308.76637,0.867469012737,972,256,13.416195077,2.95424250944,-4.12531221849,7.50433748549,262144,0,0.132519734081,1541644a2b578b97945f4f7f3093d497f39475f8d40d85076351b36b629835e6,f1226ffe1e8887aea034bec9a2137cc87157798db6a4382bac4fb3caf55e375e,0.556807935238,145963.859375,524198.005076,1,0.984649658203,false,0.86674373295
twopatterns__b1,twopatterns,b1,ts,alternate,12288,0,12288,12288,12288,12288,48.6600438242,1,128,96,8.87983741426,2.95424250944,-1.39505935519,9.65990213177,12288,12288,0.202612096666,2fe11d47685e2762b8106fc456a63c45530858e391970a2515c47a1b86c4323b,8db453d02d137ae1466848fe6c181ec66cfe37f37c487d217564094498b912ed,0.575909932454,7076.78125,7.60607661979,1,0.984649658203,true,0.896479282465
twopatterns__b2,twopatterns,b2,ts,alternate,16384,0,16384,16384,16384,16384,330154.132127,1,128,128,27.0868267037,2.95424250944,-1.39505935519,9.65990213177,16384,0,0.202612096666,2fe11d47685e2762b8106fc456a63c45530858e391970a2515c47a1b86c4323b,8db453d02d137ae1466848fe6c181ec66cfe37f37c487d217564094498b912ed,0.728850364685,11941.484375,43259.9592358,1,0.984649658203,true,0.896479282465
twopatterns__b3,twopatterns,b3,ts,alternate,32736.671875,2.05437557043,32731,32741,32736.671875,32736.671875,1420371.36087,0.999043941498,128,256,13.416195077,2.95424250944,-1.39505935519,9.65990213177,32768,0,0.202612096666,2fe11d47685e2762b8106fc456a63c45530858e391970a2515c47a1b86c4323b,8db453d02d137ae1466848fe6c181ec66cfe37f37c487d217564094498b912ed,0.730273723602,23929.609375,368900.857115,1,0.984649658203,true,0.896479282465
wafer__b1,wafer,b1,ts,alternate,14250.109375,4.87697776388,14240,14264,14250.109375,14250.109375,67.2412652358,0.983037346509,150,96,8.87983741426,2.95424250944,-1.80098772119,3.66287313939,14496,14688,0.277119889157,eaafc3e78cf2a1bfa74e34abc4cbd99be5b04f1c302aa08268daa11543323e06,85d38725fa4a8f6df52cffb725c96204c3bda2d8af0eba42fc48efadbc95b025,0.533390676738,7732.03125,10.5105169499,1,0.984649658203,false,0.726990271859
wafer__b2,wafer,b2,ts,alternate,19186.375,3.09989919191,19180,19194,19186.375,19186.375,456226.090697,0.992672547599,150,128,27.0868267037,2.95424250944,-1.80098772119,3.66287313939,19328,128,0.277119889157,eaafc3e78cf2a1bfa74e34abc4cbd99be5b04f1c302aa08268daa11543323e06,85d38725fa4a8f6df52cffb725c96204c3bda2d8af0eba42fc48efadbc95b025,0.69617992679,13455.765625,59779.1157685,1,0.984649658203,true,0.726990271859
wafer__b3,wafer,b3,ts,alternate,37628.109375,7.14824538676,37609,37643,37628.109375,37628.109375,1962751.36444,0.973409286398,150,256,13.416195077,2.95424250944,-1.80098772119,3.66287313939,38656,256,0.277119889157,eaafc3e78cf2a1bfa74e34abc4cbd99be5b04f1c302aa08268daa11543323e06,85d38725fa4a8f6df52cffb725c96204c3bda2d8af0eba42fc48efadbc95b025,0.697315342379,26955.421875,509768.558134,1,0.984649658203,false,0.726990271859
```

**The distribution of the primary statistic over the 24 primary cells** (plan Task 14
Step 7 requires that it be reported before the freeze; `prereg/mu-v1/degeneracy_report.json`
and the 24 primary rows of the CSV):

| Domain | `unstable_count` min / median / max | `frac_unstable` min / median / max | Spearman(`unstable_count`, `n_modes`) |
|---|---|---|---|
| `ts` (9 cells) | 1,470.19 / 12,288 / 122,650.63 | 0.911640 / 0.984650 / 1.0 | 1.000 |
| `audio` (6) | 98,201.92 / 131,038.70 / 261,797.91 | 0.997925 / 0.999227 / 1.0 | 0.956 |
| `tab` (9) | 1,831.38 / 6,349.77 / 20,602.89 | 0.706549 / 0.874210 / 0.989743 | 0.996 |

- `trigger_fires` = **false**: `all_saturated` and `all_zero` are both false.
- `n_saturated` = **10** of 24 (`frac_unstable` ≥ 0.99): `audiomnist` b1–b3, `elecdev` b1–b3,
  `forda__b2` and `sc35` b1–b3. `n_zero` = **0**. Four cells are at exactly 1.0: `elecdev`
  b1–b3 and `sc35__b2`.
- `n_distinct`: `unstable_count` 24, `frac_unstable` 21 (the four cells at 1.0 tie), `mu_max`
  24.
- `frac_unstable_range` = [0.706548996914, 1]; `frac_unstable_eq_range` = [0.376832561728,
  0.762591679891].
- `n_modes`, the number of valid (k, ℓ) pairs, is the number of valid data modes times the
  predictor's valid modes, 96 for B1 (whose W_p has rank pred_dim = 96 of 192), 128 for B2 and
  256 for B3. For example `elecdev` (96 data modes, none excluded) has 9,216, 12,288 and
  24,576.

**Does the count measure dimensions rather than stability?** In large part, yes, and this is
stated plainly because the freeze must say what was seen. Near saturation the count is
essentially `n_modes` (07 D9 scope risk 2), and within each domain it ranks the primary cells
almost exactly as `n_modes` does (the last column above). Ten cells are saturated, all of the
audio domain among them. So, at the D6 init, H1's μ-count is close to "the number of data modes
times the predictor width". This is what P0 observed; it predicts no benefit value, and the
hypotheses and their statistics stay exactly as filed (user decision, §16.3). §13 states the
scope risk and §18 the decision.

**The I.8 equilibrium readout** (`frac_unstable_eq`, report-only in 07 D9; an **exploratory
secondary** by the user's P0 decision, 04 §7.5) spans 0.376833–0.762592 over the primary cells
(ts 0.387–0.763, audio 0.526–0.712, tab 0.377–0.716). It removes the init scale from the
predictor side, so it is the one filed readout that is far from saturation. It has no
confirmatory status and no threshold (§10.6).

**H3b's predictor-side ordering** (07 D11). T_b is the geometric mean of t_ℓ = 0.5/s_ℓ over
the non-excluded modes and the 64 D6 draws, filed as `pred_factor_scalar`. The data-free value
from 07 Appendix A.1 is T_B1 = 8.88, T_B2 = 27.1, T_B3 = 13.4, so the predicted ordering is
**B2 > B3 > B1**.

**Filed at P0** (`pred_factor_scalar`, the same on every row of a backbone): **T_B1 =
8.87983741426, T_B2 = 27.0868267037, T_B3 = 13.416195077**. The filed ordering is **B2 > B3 >
B1**, the same as the data-free value, and it is the one H3b uses. T_b does not depend on the
data, which is why the two agree to the printed digits (07 D11).

---

## 8. Controls: the H5 trivial baselines (05 §4.2 item 5; 04 §6)

**Why they freeze with the predictions.** C1–C5 are CPU quantities. Filed now, none of them
can be re-tuned after the outcomes are visible. C6 needs one epoch of training, so its
*definition* is frozen here and its values come from the training logs.

| # | Control | Exact definition (04 §6) | Filed as |
|---|---|---|---|
| C1 | Dataset size | log₁₀(n_train), the train-split sample count | `c1_log_size` |
| C2 | Spectral-decay slope | OLS slope of log λᵢ on log i over ranks i = 1…min(64, #nonzero), #nonzero = #{λᵢ > 10⁻¹²·λ_max} (strict), on **`lam_centred`**: the eigenvalues of the centred (not standardized) covariance of the same flattened raw-token subsample μ used. Centred so that the mean's rank-one term does not dominate λ₁ (07 §8 item 9) | `c2_spectral_slope` |
| C3 | Intrinsic dimension | MST estimator of arXiv:2606.03338 on the raw tokenized 2,048-sample medprobe set, quoted verbatim in 04 §6.1 with every free choice pinned (P1–P13). The log-log slope m is filed always; d = 1/(1 − m) only when m < 1. **H5 ranks C3 by m** | `c3_mst_slope`, `c3_mst_id` (empty when m ≥ 1) |
| C4 | Data-side-only μ | #{k : r_k·t̄ > 1}, with t̄ the geometric mean of t over all valid predictor modes, all 64 draws, all three backbones and the 24 grid cells. **Dataset-level**: one number per dataset, the same for its three backbones (07 D10: the predictor-side factor is one grid-wide constant, so the count varies only with the data side) | `data_side_only` |
| C5 | Predictor-side-only μ | the mean over draws of #{ℓ : r̄·t_ℓ > 1}, with r̄ the geometric mean of r over the valid data modes of the 24 grid cells; per backbone and p_tgt | `pred_side_only` |
| C6 | One-epoch diagnostic | OLS slope of centred RankMe over the epoch-0→1 snapshots (0, ¼, ½, ¾, 1) per pretraining run; per-cell value = mean over the cell's 3 pretrain seeds | from training logs (§10.5) |

**C3's pinned choices, in brief** (04 §6.1, Flag 11). Repeated rows count once (P1);
n_min = Δ = 128, sizes {128k ≤ N} with the endpoint N included (P2–P4); **R = 8** subsamples
per size n < N and the full set once at n = N, the one deliberate deviation from the paper's
Algorithm 1 (P5); a fresh `default_rng(0)` per call in a pinned draw order (P6); `pdist`
distances and an explicit sparse MST graph (P7–P8); OLS of the per-size mean of ln L on ln n
(P10); m always, d only when m < 1 (P11–P12). Why rank by m: 1/(1 − m) is strictly increasing
on m < 1, so the ranks agree wherever d exists, and m stays defined where d does not. Why
R = 8: with one draw per size C3's seed noise reaches a CV of 16% at high d, and a control
weakened by its own noise would be a strawman; averaging makes it as strong as reasonably
possible, which is conservative against our own hypothesis.

**C4 and C5's evaluation order** (07 D10). Each geometric mean is exp(mean(log v)) over the
grid cells concatenated in sorted `cell_id` order, values in (draw, mode) row-major order.
The anchor and every non-grid row are excluded from both means and take their backbone's grid
values. Each non-grid row still gets C4, C5 and T_b.

**The H5 test** (04 §7.5; user decision, closure Q6, copied under H5 in §5). For each control
c, ρ_pooled(c) is computed by H1's estimator (§10.6). A **paired** cluster bootstrap evaluates
μ and the control on the same resampled datasets and seeds, giving
**Δρ_c = ρ_pooled(μ) − |ρ_pooled(c)|**. The absolute value is there because a practitioner can
flip a control's sign for free: a strongly *inverse* control is a threat, not a weak
predictor.

- The one-sided 90% lower bound is the 10th percentile of the paired-bootstrap Δρ_c (closure
  register A50). C6 is recomputed inside each replicate from the same resampled Arm P seeds
  as d, so the pairing holds for it too.
- **Falsified** iff some control's lower bound is ≤ 0. **Pass** iff every control has
  Δρ̂_c ≥ 0.10 and a lower bound > 0. Otherwise **not supported**.
- **An undefined Spearman.** Inside a replicate, a domain whose Spearman is undefined for a
  control (the control is constant over the domain's cells) is dropped for both μ and that
  control in that replicate, and the domain weights are renormalized (a paired drop; user
  decision, closure Q6). If it is undefined on the full data, the domain is dropped **for both
  μ and that control in that comparison**, as in a replicate, and the report says so; μ's
  comparisons with the other controls keep the domain. A replicate in which no domain is
  defined for a comparison is discarded, the CI uses the remaining replicates, and the number
  discarded is reported (controller ruling R-a, 2026-11-18, a reading of the user's Q6 bundle
  B21; for user confirmation at G1, §16.4).
- Dataset-level controls (C1–C4) tie across a dataset's three backbones; ties take average
  ranks. C3 enters through m (`c3_mst_slope`), never through d.

**What P0 already fixes about the controls** (read from the filed CSV; a fact about the
controls, not about benefit):

- **C4 is constant in the audio domain**: `data_side_only` = 1,024 for all six audio primary
  cells, because every one of the 1,024 data modes of both audio datasets is unstable against
  t̄. Its Spearman with d is therefore undefined on the full audio data, and under the rule
  above **the audio domain is dropped from the μ-versus-C4 comparison**, for both μ and C4,
  with disclosure. That comparison runs on the time-series and tabular domains, with the
  weights renormalized as in a replicate, (9·ρ_TS + 9·ρ_TAB)/18, or (9·ρ_TS + 6·ρ_TAB)/15 after a tabular drop; μ's comparisons with
  C1–C3, C5 and C6 keep all three domains. Filed C4 values: `ts` 16 (`pendigits`), 96
  (`elecdev`), 496 (`forda`); `tab` 21 (`helena`), 49 (`jannis`), 81 (`adult`).
- **C5** (`pred_side_only`) takes one value per backbone, 96 / 128 / 256 for B1 / B2 / B3, so
  it varies within every domain. C1, C2 and C3 vary within every domain.
- **How closely μ already tracks C4 and C5** (recomputed for this round from the cell files;
  within-domain Spearman over the primary cells, μ against a control, **not** against
  benefit). These are observations: they decide nothing, and H5 stays exactly as filed. The
  six separate comparisons were designed before P0 (RQ H5; 04 §7.5), not because of these
  numbers.
  - In **every one of the 8 primary datasets** the count orders the backbones B1 < B2 < B3,
    which is C5's order (96 < 128 < 256).
  - The count sits close to its ceiling `n_modes` = n_valid_data × L_valid (§7). In every
    primary cell C5 equals L_valid (96 / 128 / 256), and C4 equals n_valid_data in every
    time-series and audio cell and nearly so in tabular (`adult` 81 of 82, `helena` 21 of 27,
    `jannis` 49 of 54).
  - So within a domain μ's ranking is almost a function of C4 and C5: ρ(count, `n_modes`) =
    1.000 (ts), 0.956 (audio), 0.996 (tab), and ρ(count, C4 × C5) = 1.000, 0.956, 1.000.
    Separately, ρ(count, C4) = 0.949 (ts), undefined (audio, C4 constant), 0.791 (tab), and
    ρ(count, C5) = 0.316 (ts), 0.956 (audio), 0.580 (tab).
  - The product C4 × C5 (or `n_modes`) is not itself one of the six controls. H5 compares μ
    with C4 and with C5 one at a time.
  - The predictor-side factor T_b orders the backbones B2 > B3 > B1 (§7), which is not the
    count's order.

  *What a reader should take from this.* If μ beats C4 and C5 in H5, it does so although its
  within-domain ranking is close to their product; if it fails against one of them, these
  numbers are the likely reason. §13 makes the same disclosure for saturation.

---

## 9. Recipe parametrization (05 §4.2 item 6; 01 §4; `configs/backbones/*.yaml`)

The predictor dims and the init distribution are μ's predictor-side inputs (07 D5–D6). The
depths, the trunk and the EMA schedule are frozen recipe pins that do not enter μ (07 D5,
D12). All of them are in the hashed YAML, so the filed prediction and the trained network
cannot disagree about the recipe.

| | B1 (Transformer) | B2 (conv/TCN) | B3 (MLP-Mixer) |
|---|---|---|---|
| `d_fam` (trunk width = probe feature dim) | 192 | 128 | 256 |
| Trunk | pre-norm ViT, depth 12, heads 3, MLP ratio 4, GELU, final LayerNorm | width 128, 4 stages × 3 residual blocks, GroupNorm(8); 2D kernel 3; 1D kernel 9, dilations TS (1, 2, 4, 8), tabular (1, 1, 2, 2) | depth 8, token MLP hidden 128, channel MLP hidden 1,024, final LayerNorm |
| Predictor (`pred_dim`, depth, heads, MLP ratio) | 96, 6, 3, 4 | 128, 3, 4, 4 | 256, 2, 8, 4 |
| Predictor final LayerNorm before the output projection | yes | yes | yes |
| `init.pred_proj` (μ input) | `trunc_normal_(std 0.02, a = −2, b = 2)`, bias 0 | same | same |
| `init.tables` (positional, channel, mask vector, mask query) | `trunc_normal_(std 0.02, a = −2, b = 2)` | same | same |
| Every other module | torch default init | same | same |
| EMA (not a μ input, D12) | m₀ = 0.996 → 1.0, linear over the epoch cap's step count | same | same |

Notes:

- The predictor dims and depths are binding; ED §3's approximate predictor parameter counts
  did not match them and were corrected (01 Flag 1).
- The bounds a = −2, b = 2 are absolute, 100 SD at std 0.02, so they never bind (07 §2.4).
- The init-gain grid for the two smoke runs is §6.2.
- Built parameter counts for the 64-token cell: B1 6,075,072, B2 4,199,168, B3 6,103,296,
  all far below the 30 M ceiling of `research/constraints.md` (01 §8, Flag 21).
- `prereg/recipes-v1.csv`, written by `param_report.py`, has one row per (dataset ×
  backbone) with `embed_params`, `trunk_params`, `predictor_params` and `total_params`. It has
  no Arm-S head column, because the head is not part of the JEPA recipe and depends only on the
  class count (01 §8, Flag 21).

**The hashes** (`sha256sum` on the freeze candidate, 2026-11-18, equal to the same four lines
of the controller's `prereg/MANIFEST-v1.sha256`; the frozen set is unchanged since P0, §3).
`prereg/recipes-v1.csv` was written at P0 by `uv run --frozen python -m
jepa_mu.models.param_report --out prereg/recipes-v1.csv` (3 s, exit 0;
`docs/audits/p0/p0-run-2026-11-18.log`) and committed in `19459bd`.

**Re-running it.** `param_report.py` is not in the frozen set. Since `f21e44b` (after P0, §15
part C, C9) it refuses an existing `--out` unless given `--force`, and it resolves its default
paths from the repository root; its output bytes are unchanged. So a skeptic writes to a scratch
path and compares: `uv run --frozen python -m jepa_mu.models.param_report --out
<scratch>/recipes-v1.csv`, then `cmp <scratch>/recipes-v1.csv prereg/recipes-v1.csv`. Run that
way on the freeze candidate, it exited 0 and `cmp` found the bytes identical.

```text
f3808f7d6ebb40e3444837fefa0f041f80a080f44384bdd259989abf105fb1c7  prereg/recipes-v1.csv
2b674acdc3c92db9c8c62aad6204a520e680b7924c514e5cc03892274347863b  configs/backbones/b1.yaml
76dad495f5f7d38524146fc7d177ec84a74fe52aa1fc02385d3daa934927dae6  configs/backbones/b2.yaml
bb034347586f902146e4e65e3986523d07782da0676233ac238a5b0dab444af3  configs/backbones/b3.yaml
```

The manifest in §19 is the record, and these four lines must appear in it unchanged.

---

## 10. Measurement protocol (05 §4.2 item 7; 04 §1–§5, §7)

These are the instruments H1–H5 are scored on. They freeze with the thresholds, because an
instrument chosen after the outcomes could move them. "A*n*" below is work order *n* of the
pre-freeze closure register (`docs/superpowers/phase2-prep/closure-register.md` §3): an
executor pin, accepted by the controller, that fixes a detail two careful implementers could
otherwise write differently. The canonical text of each is in 04 (or 02), cited per item.

### 10.1 The fixed layer (04 §1)

Every endpoint and every mediator reads the encoder's **terminal feature map**: the output of
the final encoder block, after the encoder's final normalization, **mean-pooled** over the
token or position axis (B1: final block after the final LayerNorm, mean over tokens; B2: last
stage, global average pool; B3: final block, mean over tokens). The attentive probe reads the
same layer un-pooled. There is no layer search and no pooling search, in any arm. Why: a
validation-selected layer can reverse readings (arXiv:2610.32067), and the quantity under
study is a contrast at the same layer of the same architecture, so the layer's suboptimality
largely cancels. Features are extracted once per retained checkpoint (the primary,
plateau-stopped checkpoint of every run and, for seed 0, the fixed-horizon H_fix checkpoint),
in eval mode, float32, cached, and every endpoint reads the same bytes.

**Which encoder** (user decision, 2026-11-18, closure Q4; 04 §1). Every endpoint, probe,
snapshot and mediator reads the **online** encoder. For Arm P the EMA teacher is stored
alongside it at every retained checkpoint, and it is used only for the training targets and
the validation loss. *Why:* the mediators already read the online encoder, so one encoder for
every instrument keeps the chain μ → realized rank → benefit a statement about a single
network.

### 10.2 Primary endpoint: frozen linear probe (04 §2)

| Component | Pin |
|---|---|
| Probe | `BatchNorm1d(d, affine=False)` → `Linear(d, C)`; no dropout, no hidden layer |
| Input | cached mean-pooled terminal features (§10.1), train split |
| Optimizer | AdamW, weight decay 0, cosine decay to 0, 100 epochs, batch 1024 |
| LR | from the symmetric grid **{3e-4, 1e-3, 3e-3}**, chosen by validation accuracy, independently per (cell, arm, training seed); the same grid and rule everywhere. G3's cut of the *pretraining* sweep to two points never touches this probe grid (closure register A41) |
| Fits and LR selection | each (run, checkpoint) gets **9 fits** (3 LRs × 3 probe seeds). The LR is chosen by the mean over the 3 probe seeds of val top-1 at epoch 100; ties go to the smaller LR. The endpoint is the mean over the 3 seeds of test top-1 at the chosen LR (A38). *Why:* one LR per run, shared by its probe seeds, keeps the rule a single deterministic function of validation data, so no seed can pick a lucky LR for itself |
| Fit mechanics | `drop_last=False`; a reshuffle every epoch from the probe seed's generator; cosine stepped per step to 0 with no warmup; BN in train mode while fitting and in eval mode (running stats, momentum 0.1) at val and test (A38) |
| Device | linear probes and kNN on **CPU** in float32, with a thread count fixed at G3 and recorded in the environment fingerprint; the attentive probe on the GPU (A37). *Why:* floating-point results differ by device, and CPU probes cost 0 GPU-h |
| Loss, endpoint | cross-entropy; **top-1 test accuracy**, evaluated once, at the end |
| Probe seeds | 3 per training run (probe init and data order); per-run endpoint = mean over probe seeds |
| Checkpoint | primary: the **plateau-stopped** checkpoint; sensitivity: the capped-horizon checkpoint (seed 0 only, H_fix = the epoch cap), same protocol, reported as a re-read through Δ_fix = (Arm P seed 0 at H_fix) − (the mean of the 5 Arm S primaries), a point estimate with no seed CI (04 §2, A27) |
| Count | **2,664 linear fits** (296 probed checkpoints × 9: 72 Arm P primaries, 24 H_fix, 6 anchor primaries, 2 anchor H_fix, 120 Arm S, 72 Arm R) plus 216 attentive fits (04 §2) |

Why a 3-point grid is not tuning: the optimal probe LR shifts with the pretraining setup
(arXiv:2501.18452), so one global LR would favour whichever arm it suits. A grid chosen on
validation is a symmetric, deterministic rule applied identically to every arm.

### 10.3 Secondary endpoints and audits (04 §3)

- **kNN** (04 §3.1). Cosine similarity on L2-normalized features; gallery = the train split
  minus val, queries = test; k ∈ {10, 20, 200}. The vote weights are exp(s/τ), with s the
  cosine similarity and τ = 0.07; each class scores the sum of its neighbours' weights, and
  ties go to the smallest class index (A42). Computed on every probed checkpoint of every arm.
  "Ranks only" means it feeds only the within-domain Spearman of a kNN-based benefit column,
  which is secondary.
- **Attentive-probe delta** (04 §3.2). On **Arm P's** seed-0 primary checkpoint of each of the
  24 grid cells: LayerNorm on keys and values, then cross-attention from 4 learned queries
  (init N(0, 0.02)) with 4 heads at width d_fam; no MLP and no residual; the concatenated query
  outputs go through `BatchNorm1d(affine=False)`, then Linear (A44). Trained with §10.2's
  recipe (3 LRs × 3 seeds), on the GPU, ≈ 1.5–3.5 GPU-h in all (an estimate). Reported as the
  domain mean of (attentive − linear) test accuracy, with its parameter count. Context only;
  never an input to H1–H5.
- **Arm R floor** (04 §3.3). A random-init encoder, seed-matched to Arm P's 3 inits (02 §3),
  the same probe protocol, reported per cell. The encoder is evaluated in eval mode at init,
  with BatchNorm running statistics at their init values and no recalibration; **the anchor has
  no Arm R** (A45). *Why no recalibration:* recalibrating on data would give the floor a small
  piece of training, and it would no longer mean "any features at all".
- **Retrieval-vs-chance audit** (04 §3.4; renamed from "retrieval-bits", closure register
  A43). On the **primary checkpoint** of every Arm P run and of the anchor, read with the
  **online** encoder. The cell's 2,048-sample medprobe set is embedded twice under two
  independent masks from the cell's pinned mask distribution, drawn through the cell's own
  sampler with **mask seeds 1001 and 1002**, mean-pooled and L2-normalized. Each view-1
  embedding ranks all 2,048 view-2 embeddings by cosine, ties broken by index; top-1 and MRR
  are recorded. The null is 1,000 random permutations of the correspondence. A cell is
  **flagged degenerate** iff its MRR is below the null's 99.9th percentile. Nothing is
  expressed in bits: MRR against a permutation null is what is computed, and a "bits" label
  would imply an information estimate that is never made. A flagged cell is **never
  excluded**: a collapsed representation is what low μ predicts, and excluding it would
  amputate the prediction's range. The flag is for interpretation only.

### 10.4 The benefit metric (04 §4)

- acc(r) = the mean over its 3 probe seeds of run r's top-1 test accuracy.
- Δ_cell = mean over the 3 Arm P seeds of acc − mean over the 5 Arm S seeds of acc
  (percentage points). No seed is ever dropped.
- d_cell = Δ_cell / s_pooled, with
  s_pooled = sqrt(((n_P − 1)·s_P² + (n_S − 1)·s_S²) / (n_P + n_S − 2)), n_P = 3, n_S = 5.
  A Hedges-corrected d, J(m)·d with the exact gamma form
  J(m) = Γ(m/2) / (√(m/2) · Γ((m − 1)/2)) and m = n_P + n_S − 2 = 6, so **J = 0.8686** (the
  usual approximation would give 0.8696), is reported as a sensitivity column (A46).
- CI: a two-stage cluster bootstrap, B = 10,000 (resample training seeds per arm, then each
  resampled run's probe seeds), percentile 95% CIs for Δ and d. These are reported for every
  cell.
- **Sign-resolvability** (user decision, 2026-11-18, closure Q3; the Q3 gloss is copied in §5).
  A cell is sign-resolvable iff its 95% **hybrid interval** for Δ excludes 0, strictly (0 on
  the boundary is not resolvable). Only this call uses the hybrid:
  - the two-stage bootstrap above supplies the **standard error** only: per arm, the variance
    of the bootstrap arm means is rescaled by n/(n − 1) (n_P = 3, n_S = 5), and SE(Δ̂) is the
    square root of the two rescaled variances' sum;
  - the interval is Δ̂ ± t₀.₉₇₅,df · SE, with df from Welch–Satterthwaite on the per-run means:
    df = (s_P²/n_P + s_S²/n_S)² / [(s_P²/n_P)²/(n_P − 1) + (s_S²/n_S)²/(n_S − 1)];
  - the SE, the df and both bounds are columns of `results/benefit.csv` (`delta_se`,
    `delta_df`, `delta_hybrid_lo`, `delta_hybrid_hi`; 04 §7.8), so anyone can re-check a
    cell's call.

  *Why.* A percentile bootstrap over 3 and 5 runs treats the observed runs as the whole
  population and uses normal quantiles where a t with about 4 degrees of freedom is honest. In
  the closure register's simulation it called a true-zero cell resolvable 13.5–15.9% of the
  time, against the nominal 5%; the hybrid does so 2.9–4.5% of the time (04 §4).
  *What it costs* (A59; the Q3 gloss's correction of RQ:446): the unresolvable band is wider
  than the "≲ 1 pt by design" RQ §6 states. At a per-run SD of 1.5 pts, only about half of the
  cells with a true 3-pt benefit resolve, so H2's underpowered verdict is the honest outcome
  when benefits are small.
- A cell without a complete seed set at analysis time (a run that reached `failed` and could
  not be completed, 05 §5.5 item 1) is **not resolvable** and stays in the 24 (or 21)
  denominator (user decision, closure Q1).

### 10.5 Mediator instruments (04 §5)

- **Snapshots.** The fixed 2,048-sample medprobe set (03 §5.3: a fixed subset of the train
  split drawn with `rng(0)`, indices hashed; the whole train split for the four alternates with
  fewer than 2,048 train samples), embedded by the online encoder (eval mode, terminal layer,
  mean-pooled, float32): at step 0, **every ¼ epoch for epochs 1–5**, every 5 epochs after
  that, at the primary (plateau) checkpoint and at the final step. Quarter-epoch snapshot k
  (k = 1…20) is taken at step round_half_up(k · spe/4), with spe the fixed steps per epoch;
  later ones at every 5th epoch boundary; the x-axis is step/spe. When spe < 4 (the 900-row
  train splits), duplicate steps collapse to one snapshot, and the slope uses the distinct
  points, with their count logged (02 §6.2, A28–A30). The full singular-value vectors are
  logged (float64 CPU `svdvals`), so any aggregate can be recomputed without retraining.
  Snapshots are appended to the run's log and never recomputed.
- **Effective rank.** RankMe (arXiv:2210.02885) = **exp**(−Σ p_i log p_i), with
  p_i = s_i / Σ_j s_j over all min(2048, d_fam) singular values of the 2,048 × d embedding
  matrix; 0·log 0 = 0 and no ε is added; **not** normalized by d_fam (A47). Uncentred and
  centred (after subtracting the column mean) are both logged, and H4's trajectory summary
  uses the **centred** one. No analysis treats higher rank as better per se.
- **Realized unstable-mode count.** #{i : s_i(t) > κ·s_i(0)} on the centred spectrum, with
  **κ = 1** at **t = the end of epoch 5**. The count is strict (>), and i indexes the
  descending-sorted singular values at both times; the per-cell value is the mean over the
  3 seeds, a float (A48). Pre-listed secondaries κ = 2 and t = epoch 2 are reported and never
  promoted.
- **Early-rank slope (H4's L1 quantity).** The OLS slope of centred RankMe over all snapshots
  in **epochs 0–5** (21 points: step 0 and the 20 quarter-epoch snapshots), per run; per-cell
  value = the mean over the cell's 3 pretrain seeds.
- **One-epoch diagnostic (C6).** The OLS slope of centred RankMe over the epoch 0 → 1
  snapshots (0, ¼, ½, ¾, 1), per run; per-cell value = the mean over 3 pretrain seeds.
- **H4's links.** L1 = within-domain Spearman(μ unstable-mode count, early-rank slope);
  L2 = within-domain Spearman(early-rank slope, d); L3 is H1. The mediation inequality uses
  the early-rank slope.

### 10.6 Statistical analysis plan (04 §7)

- **Cells.** 24 = 3 backbones × 8 datasets: TS 9, audio 6, tabular 9. After a gate-3 tabular
  drop, 21: TS 9, audio 6, tabular 6, and every per-domain statistic runs on its domain's
  actual cells. Spearman ties take average ranks. Between-cell inference resamples datasets
  as clusters (a dataset's three backbone cells together); within-cell inference resamples
  training seeds, with probe seeds nested. B = 10,000, except B = 2,000 for H3.
- **Bootstrap mechanics** (04 §7 opening; A39). Every analysis draws from its own
  `np.random.SeedSequence([20261118, 900, analysis_id])`: `SeedSequence` accepts integers only,
  so 900 is the fixed namespace tag for analysis streams, and `analysis_id` is fixed here, so
  that scoring code written after the freeze cannot choose it (04 §7, the review r1 table;
  an executor pin, listed for user confirmation at G1, §16.4):

  | `analysis_id` | Analysis that draws randomness |
  |---|---|
  | 1 | the per-cell two-stage bootstrap of §10.4 (Δ, d, the SE behind the hybrid interval) |
  | 2 | H1's nested cluster bootstrap (ρ_dom and ρ_pooled) |
  | 3 | H2's stratified bootstrap of balanced accuracy |
  | 4 | H3's full-pipeline bootstrap (B = 2,000), including the H3b refits |
  | 5 | H4's links (L1, L2 and the mediation inequality share one set of replicates) |
  | 6 | H5's paired bootstrap (μ and C1–C6 share one set of replicates) |
  | 7 | the exploratory `frac_unstable_eq` CI |
  | 8 | the retrieval audit's permutation null (§10.3), one per run |
  | 9 | the anchor-OK CI (each anchor cell's early-rank-slope CI, resampling its P seeds; §5 H4) |

  Analyses 1 and 9 run once per cell and append the cell's integer position in
  `results/cells.csv` as a fourth element. Analysis 8 runs once per run and appends that
  position and the run's `seed_index`, so its key is
  `[20261118, 900, 8, cell_position, seed_index]`. These keys cannot collide with 06 §6.2's
  5-element training keys `[20261118, cell_id, arm_id, seed_index, stream_id]`, because the
  second element is 900 here and a cell id (0–25) there. Every other analysis draws one
  stream, in a fixed order: replicates 0…B − 1 outermost, and inside each replicate the
  domains in the order TS, audio, tabular. This holds for every pooled estimate (04 §7, as
  amended in docs batch 5 fix round 2, after P0's outputs had been read; §15 part C). The
  disattenuation splits and the leave-one-out ranges draw nothing. Percentiles use
  `np.percentile(…, method="linear")`. In a nested replicate, a dataset drawn twice gets
  independent seed resamples. **Every CI is conditional on the fixed test sets**: no test
  example is resampled, so the estimand is "benefit on these pinned test sets". *Why:* a CI
  that silently depended on a shared stream or on numpy's default percentile rule would change
  when someone reordered the analyses.
- **Spearman** (A40) = the Pearson correlation of average ranks (ties averaged), never the
  1 − 6Σd² shortcut, which is wrong under ties. μ is read from `predictions-v1.csv` as filed.
- **H1.** ρ_dom = Spearman(μ unstable-mode count, d) per domain.
  ρ_pooled = (9·ρ_TS + 6·ρ_AU + 9·ρ_TAB)/24, or (9·ρ_TS + 6·ρ_AU + 6·ρ_TAB)/21 after a drop.
  Its CI comes from a nested cluster bootstrap (datasets within domain, training seeds within
  cell), percentile 95%. The verdicts and the undefined-Spearman rules are those of §5 (pass,
  falsified, not supported; closure Q2 and Q6; the controller's full-data ruling).
- **H1 leverage diagnostic (report-only).** Each ρ_dom is also reported as its
  leave-one-dataset-out range (min and max over dropping each dataset's backbone triplet). It
  never enters a pass/fail decision; it makes a leverage-driven correlation visible. In a
  two-dataset domain (audio), dropping one dataset leaves 3 cells, so the leave-one-out
  Spearman takes only values in {−1, −½, ½, 1} when no ties occur; it is reported, not
  interpreted (A51).
- **The global gate (secondary, demoted).** The global Spearman over all cells, reported with
  a disattenuated companion ρ_obs/√R̂. R̂ comes from the 30 pinned disjoint seed splits (3 P
  splits 1-vs-2 × 10 S splits 2-vs-3), the mean of their split-grid Spearman correlations,
  Spearman–Brown-corrected (R̂ = 2r̄/(1 + r̄)). Each split pairs the 1-P half with the 3-S
  half, 1P+3S | 2P+2S (4 runs each), for example A = {P0; S0, S1, S2} and B = {P1, P2; S3, S4}.
  R̂ ≤ 0 means "not estimable", and |ρ_disatt| > 1 is reported as is and flagged (04 §7.6;
  A49).
- **H2.** Per domain, over sign-resolvable cells only (the hybrid interval, §10.4): balanced
  accuracy ½·(TPR + TNR) with "benefit > 0" as the positive class and the §6.1 predictor. CI: a
  stratified bootstrap over resolvable cells (positives and negatives resampled separately),
  95% percentile. The edge rule, the outcome-blind one-sided exclusion, the definition of a
  scored domain, the minimum of 2 scored domains and the verdict order are §5's list under H2
  (04 §7.3).
- **H3.** Model d_bc = m + α_b + β_c + γ_bc + ε_bc, with each cell's bootstrap variance as the
  known error stratum, estimated by the expected-mean-squares random-effects estimator of §5
  (user decision, closure Q5; it replaces fix round 1's unnamed "method-of-moments
  decomposition"): negative components set to 0 and reported, shares over the component sum,
  "not estimable" when all are ≤ 0, inference conditional on the grid's datasets;
  full-pipeline bootstrap, B = 2,000, percentile 95% CIs on the three shares. H3b refits per
  domain and compares the descending order of α̂_b with T_b's (§7); a float tie is a mismatch.
- **H4.** As §10.5, with the verdict rules of §5 (closure Q5).
- **H5.** As §8 (closure Q6).
- **Exploratory secondary: `frac_unstable_eq`** (user decision, 2026-11-18, after P0; 04
  §7.5). The I.8 readout of 07 D9 is reported as its within-domain Spearman with d, with a
  bootstrap CI alongside (`analysis_id` 7). The user decided that the readout is reported;
  the statistic and its CI are an executor reading, for user confirmation at G1 (04 §7.5,
  §16.4). It has **no confirmatory status and no threshold**, enters no
  H1–H5 verdict and is never promoted. *Why it exists:* at the D6 init μ is near-saturated on
  real data (§7), so the readout that removes the init scale is the one place where the grid
  could show a different ordering. It was added after P0's μ values were seen and before any
  benefit existed, so it is labelled exploratory wherever it appears (§15 part C).
- **Multiplicity.** The confirmatory family is exactly {H1, H2}, and both results are stated
  pass or fail in the abstract. Decisions are threshold-based, so no alpha spending is applied;
  the protection is this freeze plus fixed decision rules. Anything not enumerated in 04 is
  exploratory and labelled so.
- **Power, and what the abstract may claim** (04 §7.7; A53; user decisions, closure Q1 and
  Q3). These are planning statements from the closure register's simulations, not results:
  - H1 power at σ = 1.5 pts: 0.44 at a true within-domain ρ ≈ 0.6, 0.80–0.93 at 0.66–0.81,
    and ≥ 0.995 above 0.86. H1 is weak below about 0.6.
  - H2, under the Q1 and Q3 readings, is most likely declared underpowered unless benefits are
    ≳ 3 pts in most cells of at least two domains.
  - The abstract claims a positive result only if H1 **and** H2 both pass, the positive branch
    of the ED §9 tree. Everything else is reported as mixed.

### 10.7 Training protocol (05 §4.2 item 9; 02)

**Why training rules are frozen with the thresholds.** The question itself promises
"plateau-stopped, total-compute-matched, equal-tuning-budget arms" (RQ §1). Benefit is a
difference between two trained networks, so every rule that shapes either network can move it:
a different stopping rule, LR pick or compute cap would give a different d in every cell. These
rules are therefore as frozen as the thresholds. 02 at the freeze commit is the canonical text,
and this section copies every [PIN:G1] rule of it (closure register A01). Values that only gate
3 can fill are frozen here as *rules* and instantiated in amendment 1: the tabular epoch caps,
the per-(cell, arm) micro-batch, the sweep grid size and the SC variant.

**Arm P: objective, optimizer and schedule** (02 §1.1–§1.4, §1.8, §9).

| Item | Pin |
|---|---|
| Loss (A17) | **L = (1/B) Σ_i (1/\|M_i\|) Σ_{t∈M_i} (1/d_fam) ‖ĝ_t − LN(z_t)‖²**, in fp32: an elementwise mean over feature dimensions and masked tokens per sample, then a mean over the batch. No auxiliary loss, no regularizer beyond weight decay. *Why a mean, not a sum over d_fam:* a sum would scale the gradient by 128–256, differently per family |
| Target (A18) | `F.layer_norm(z.float(), (d_fam,), eps=1e-5)`, no affine parameters, on the EMA teacher trunk's returned latents (after the trunk's own final norm), under `no_grad` |
| Anchor targets (A19) | the predictor runs **once per target block**, 4 passes per sample, each given the context features and that block's mask queries; L is the mean over the 4 blocks; the ragged union of the blocks is never formed; block order is `simulate_multiblock_batch`'s sampling order |
| Optimizer | AdamW, β = (0.9, 0.999), eps 1e-8 |
| Weight decay (A24) | 0.05 on the `weight` of every `nn.Linear` and `nn.Conv1d/2d`, including the patch and frame projections; **0** on every bias, every parameter of a norm layer, `nn.Embedding` tables, learned positional and channel embeddings, mask tokens and predictor queries, and TokenwiseLinear's 3-D weight. By module type, never by `ndim` |
| Base LR | the single tuned hyperparameter (the sweep below). Runs that are not swept, the P1 timing runs, the two G2 smoke runs and the P6 anchor, use **1e-3** (A25: upstream's `lr: 0.001`, also the middle grid point) |
| Schedule (A23) | per optimizer step k (0-indexed), with S = spe × epoch cap (spe = steps per epoch) and W = max(3·spe, round_half_up(0.05·S)): lr_k = base·(k + 1)/W for k < W; otherwise lr_k = η_min + (base − η_min)·½(1 + cos(π(k − W)/(S − W))), η_min = base/100. The length is the **epoch cap, not the realized stop**; past S (Arm S only), lr = η_min. *Why:* plateau stopping then truncates one fixed curve, so the schedule does not depend on the stopping time |
| Batch (A21) | **256** (binding, ED §3). OOM fallback: gradient accumulation. The 256-sample batch and its one mask draw are split into micro-batches of 128 (or 64), each micro-batch loss weighted by its share of the batch; LR and schedule unchanged. The micro-batch is a per-(cell, arm) value fixed at G3 from P1's timing pass, used for the cell's sweep and all its seeds, logged, and never changed mid-run. It is exact, because B1 and B3 use LayerNorm and B2 GroupNorm, so no statistic depends on it |
| Gradient clipping | global norm 1.0 over online encoder + predictor; the same value in Arm S |
| Epoch caps | TS 300, AudioMNIST 100, SpeechCommands 80, anchor 200; **tabular = the time-cap rule** (§12.2): floor(1.6 GPU-h ÷ the mean, over the three families, of the dataset's projected full-protocol epoch time, validation included), the same for all families of a dataset, infeasible below 50 epochs (user decision, closure Q7; the divisor's reading is executor reading R-b, for user confirmation at G1, §16.4) |
| Epochs and masks (A20) | an epoch is one seeded pass over the train split minus its validation holdout; `drop_last=True`; 4 workers. Each optimizer step's masks are drawn **in the main process** by one call per step, `sample(spec, rng_mask, 256)` (`simulate_multiblock_batch` for the anchor), before any micro-batch split, from the run's mask stream; workers never draw masks. *Why:* the anchor's μ was filed for a 256-sample collated multiblock draw, and any other granularity changes the mask distribution μ describes |
| EMA (A34; not a μ input, 07 D12) | θ̄ ← θ exactly at step 0; after **every** optimizer step θ̄ ← m·θ̄ + (1 − m)·θ, in fp32; the k-th update uses m_k = m₀ + (1 − m₀)·k/S with m₀ = 0.996 and S = spe × epoch cap, so m stays below 1.0 inside the cap. Identical to the source paper's released schedule (02 §1.4) |
| Predictor init | 07 D6 for every run but the two smoke runs: `in_proj`/`out_proj` weights `trunc_normal_(std 0.02, a = −2, b = 2)`, biases 0, the predictor's positional table and mask query by the same rule, everything else torch's default. The two smoke runs multiply `in_proj.weight` and `out_proj.weight` by their g once, on a fresh start only, never on resume; each logs its own step-0 \|U\| to `runs/{run_id}/step0_mu.json` and is never re-seeded on it (§6.2) |

**Validation and plateau stopping** (02 §1.5–§1.6).

- **The validation split** is 03 §4's: a stratified 10% of the published train split with
  `rng(0)` for time series and the anchor; the official list files for SpeechCommands; the
  speaker-disjoint 8-speaker block for AudioMNIST; the stratified 90/10 split of the 80% train
  pool for tabular. Both arms hold out the *same indices*; pretraining never sees them; the
  probe fits on train minus val, picks its LR on val, and touches test once.
- **The metric**: validation JEPA loss, computed every epoch on the full validation split
  (user decision, closure Q7: no subset), with **8 fixed mask draws per validation sample**.
  The draws are per dataset, not per run: draw d ∈ {0, …, 7} uses
  `np.random.default_rng(2000 + d)`, over the validation split in index order, in batches of
  256; for the multiblock, 256 are always simulated and the first n kept for the final partial
  batch. They are stored once as `val_masks/{dataset}.npz` and hashed (controller ruling R-d,
  2026-11-18, restoring the closure audit's pin, `audit-02-training.md` item 12; an
  intermediate wording made d the dataset's registry index). The model is in `eval()` mode
  with the current EMA teacher, under `no_grad` and the training bf16 autocast; teacher
  targets are computed once per sample per evaluation and reused across the 8 draws; the
  validation loss is the mean over draws of the training loss. *Why fixed draws:* mask
  resampling noise would otherwise dominate the plateau signal; frozen draws make the metric a
  deterministic function of the weights.
- **The rule** (A15). Improvement at epoch e iff v_e < best · (1 − 1e-3), strictly. On
  improvement best ← v_e and e\* ← e; otherwise nothing moves, so a sub-threshold gain does not
  reset the count. best starts at epoch 1's value. Stop at the end of epoch e iff
  e − e\* ≥ patience **and** e ≥ W_ep + patience, with W_ep the warmup epochs and
  **patience = max(8, ceil(0.1 × epoch cap))** (TS 30, AudioMNIST 10, SpeechCommands 8,
  anchor 20). The **primary checkpoint** is the one at e\*. Arm S uses the mirror rule on
  validation top-1: improvement iff a_e > best · (1 + 1e-3). *Why relative:* JEPA loss scales
  differ across domains, so an absolute min-delta would be a different rule per domain.
- **The fixed-horizon re-read** (02 §1.6, A27, with closure Q7). Seed 0 only continues past
  the plateau to **H_fix = the epoch cap**, and the H_fix checkpoint is probed as a sensitivity
  row. The primary checkpoint stays at e\*, and cap_S uses the GPU-s accumulated at the plateau
  decision. Arm S has no continuation. The comparator is Δ_fix = (Arm P seed 0 at H_fix) −
  (the mean of the 5 Arm S primaries), reported as a point estimate, since n_P = 1 gives no
  seed CI.
- **Divergence** (A32). A run whose training or validation loss becomes non-finite stops at
  once with `stopped_by=diverged`. Its primary checkpoint is the best finite-validation
  checkpoint so far, or step 0, and it is probed like any other. It is never re-seeded,
  re-tuned or dropped, and the cell keeps its seed count.

**Arm S and the compute cap** (02 §2.1–§2.2).

- Arm S is the identical embedding and trunk with a linear head on the mean-pooled
  final-block feature, plain cross-entropy, no label smoothing, and §1.2's optimizer, weight
  decay, clipping, batch and warmup/cosine. Its cosine length is the cell's Arm-P epoch cap;
  if the compute cap ever lets it run past that, the LR holds at η_min. The only intended
  differences from Arm P are the objective and the data each step consumes.
- **Augmentation: none, in either arm.** Applied to S only it would unmatch the arms; applied
  to both it would change the JEPA objective mid-study. The cost, stated in 02 §2.1, is a
  weaker scratch baseline on audio and images than a community recipe.
- **cap_S(cell)** = the mean over Arm P's 3 seeds of (pretrain GPU-seconds at the plateau stop
  + the GPU-seconds of the 9 probe fits of the primary checkpoint when probes run on the GPU,
  and 0 when they run on the CPU, as linear probes do) (A26). The unit is accumulated
  CUDA-event GPU-seconds bracketing forward, backward, optimizer step and EMA update;
  validation, snapshots, extraction and checkpoint writes are outside the bracket. *Why not
  wall clock:* this laptop sleeps. The cap is checked at epoch boundaries, and S stops at the
  boundary whose cumulative GPU-s is nearest cap_S, at min(plateau stop, cap, 3 × the Arm-P
  epoch cap). The stop reason is logged, and a cell where every S seed hits the cap is flagged
  as budget-censored.

**The equal-tuning-budget sweep** (02 §4.2; one hyperparameter, the base LR, is tunable).

| Element | Pin |
|---|---|
| Grid | base LR ∈ {3e-4, 1e-3, 3e-3} at batch 256; the 2-point {3e-4, 1e-3} only if G3 selects it (the 25 h rule, computed once for L0-A, or level L2; §12.2), then for every cell and both arms |
| Who, horizon | each arm × each cell independently, **seed 0 only**; Arm P truncated at ceil(cap/4) epochs of the full-cap schedule, Arm S at the first epoch boundary ≥ 25% of cap_S GPU-s |
| Selection (user decision, closure Q4) | **Arm P: validation linear-probe top-1 at truncation**: features from the online encoder at each point's truncation checkpoint, the endpoint probe (§10.2, its own 3-LR grid) with probe seed 0 only; the highest val top-1 wins, ties to the lower LR. **Arm S: val top-1 of its own head.** The plateau-stop metric is unchanged |
| Rules | seed 0's init, data-order and mask streams; no plateau stop inside a sweep run; the value *at truncation* counts; a point with a non-finite loss is ineligible, and if all diverge the lowest LR is used and logged; a sweep run is never reused as a final run's prefix; the winning LR is reused for all seeds of that arm × cell |
| Order | Arm P sweep → Arm P finals (3 seeds) → cap_S → Arm S sweep → Arm S finals (5 seeds) (A02) |
| Accounting | excluded from cap_S (both arms get the same number of 25%-horizon runs, so parity holds by construction), counted against the project budget and logged |

The user's Q4 decision, as glossed on ED's tuning-parity sentence:

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q4):** **tuning parity, lines 234–236 ("a 3-point LR sweep on seed 0, winner reused
> for all seeds").** The sweep's selection metric is the same *kind* of number for both
> arms. Arm P picks the LR by validation linear-probe top-1 at the truncation checkpoint
> (probe seed 0, ties to the lower LR), and Arm S by its validation top-1. A collapsed
> encoder can reach a low JEPA loss, so selecting by JEPA loss could pick a collapsed run
> in exactly the cells where μ predicts collapse. Every endpoint reads the online encoder,
> and the EMA teacher is stored alongside. The plateau-stop metric is unchanged.
> (`02-training.md` §4.2.)

**Precision and seeds** (02 §7.1, §7.3).

- **Precision** (A31): `torch.autocast("cuda", dtype=torch.bfloat16)` around forward and loss
  in training, including the teacher forward; feature extraction, snapshots and the retrieval
  audit in fp32 without autocast; `torch.backends.cuda.matmul.allow_tf32 = False` and
  `torch.backends.cudnn.allow_tf32 = False` at process start; no GradScaler. Master weights,
  gradients, optimizer states, the EMA update and loss accumulation are fp32; μ and the
  mediator SVDs are float64 on the CPU.
- **Seeds** (A35): every stream is `np.random.SeedSequence([20261118, cell_id, arm_id,
  seed_index, stream_id])`, the ids being integer positions in `results/cells.csv` and fixed
  enums; streams 0 init, 1 data order (one generator per run, checkpointed at epoch
  boundaries), 2 masks, 3 probe (probe-seed index appended) and 4 library globals (the python,
  numpy and torch seeds and each dataloader worker's seed, from a spawned child of the run's
  `SeedSequence`, never from stream 1's own state; 02 §7.3 and 06 §6.2 after the review r1
  fixes). A sweep run uses seed 0's streams 0–2, so it has no stream of its own. The
  validation draws are their own stream (above). A cell's integer position is its 0-based row
  index in `results/cells.csv`, sorted by `cell_id` in byte order like
  `predictions-v1.csv`, assigned over the full 26-row list before any gate-3 drop, so a drop
  never renumbers the survivors (controller pin, 2026-11-18; 05 §2). *Why:* the training
  streams and the analysis streams both key on that integer. Arm R reuses Arm P's init stream, Arm S inits are independent,
  and P1 runs use the same scheme with their own cell ids. Seed indices: P ∈ {0, 1, 2},
  S ∈ {0, …, 4}. No seed is ever re-rolled: a crashed run resumes and is never restarted under
  a new seed. The G3 seed table is generated from this rule, for audit only. *Why a rule and
  not a table:* P1 runs happen before G3, so a G3 table could not seed them.

**Configs, amendments and failures** (05 §3, §4.4, §5.5).

- **Two config layers** (A05). G3 freezes `configs/runs/*.yaml` with every field except `lr`
  and `compute_cap_gpu_s`. Those two are written by the runner to
  `configs/derived/{run_id}.json` (the sweep winner; cap_S) when they become known, and each
  derived file's sha256 is recorded in the ledger when written. The preflight checks the
  frozen layer against the G3 manifest and each derived file against its ledger record. *Why:*
  the two values exist only mid-grid, so without the second layer every Arm S run would fail
  the preflight.
- **Amendment approval** (A07). Every amendment is drafted by the executor and takes effect
  only after the user approves it in writing, as its own ledger line (date, approver,
  amendment number). This covers amendment 1 (G3) and every ladder activation.
- **A training-code bug found mid-grid** (A08) is fixed on a new commit and filed as an
  amendment that lists the affected runs (those whose code path the fix touches) and what had
  been observed. The affected runs are re-executed from step 0 with their original seeds,
  funded from the reserve; unaffected completed runs stand. The preflight accepts a new
  `code_commit` only for a run config that carries the amendment number.
- **Failed runs** (A09; 05 §5.5 item 1). A run that reaches `failed` (3 attempts) blocks only
  its dependents (its cell's cap_S and S configs), never other cells. An environmental cause is
  re-executed under the same seed and config, keeping `.failed.{n}`; a code cause goes through
  the mid-grid fix rule. A run that still cannot complete is reported as missing, and its cell
  is scored under the Q1 reading (§10.4: not resolvable, kept in the denominator).
- **Checkpoints** are written at epoch boundaries only, at the first boundary at least 10 min
  after the previous checkpoint (99 §2.3 row 19; 06 §6.3), and there is no mid-epoch
  checkpointing (A13: an epoch over about 10 min only lengthens the window a crash can lose).
  A resumed run must reproduce the data stream, schedule and mask draws of an uninterrupted
  one (02 §8.4).

---

## 11. The SpeechCommands variant: the timing-only selection rule (03 §6)

**The problem it solves.** The audio tokenizer must be "pilot-fixed", but μ, which depends on
the tokenizer, freezes here, before the pilot. The resolution: the pilot never chooses *how*
to tokenize. It chooses, by a rule that reads wall-clock measurements only, among candidates
that are all enumerated, μ-scored and filed here.

| Candidate | Definition | Planning cost (replaced by the pilot measurement) |
|---|---|---|
| SC-A (`sc35`, default) | full SC train split (84,843 clips), 32×32, patch 4 | ~3.7 h/run |
| SC-B (`sc35b`) | same tokenization; stratified 50% train subsample, `rng(0)` | ~1.9 h/run |
| SC-C (`sc35c`) | same tokenization; stratified 25% train subsample, `rng(0)` | ~1.0 h/run |

**The measurement (P1, gate 2).** One B1 pretrain run on SC-A, ≤ 30 epochs, measuring
steady-state seconds per epoch after warm-up, and peak VRAM; since the user's closure Q7
decision it measures the **full protocol** (validation every epoch on the full val split,
snapshots and checkpoint writes inside the timed loop; no plateau stop), and the other two
families and Arm S get their own timed runs (05 P1; §12.2). Projected full-run cost = the
80-epoch cap × the measured s/epoch ÷ the thermal discount D (defined in §12.2, with A14's
late-window clause), plus probe overhead: Arm P is projected at its epoch cap, not at a plateau
(closure Q7). Subsample candidates scale by their
sample fraction.

**The frozen selection rule, verbatim from 03 §6** (gate-1 text, applied verbatim at gate 3):

> **The frozen selection rule (gate-1 text, applied verbatim at gate 3):** choose the first
> candidate in the order A → B → C whose projected P4 block (9 pretrain runs + 15 scratch
> runs) keeps the **re-budgeted whole-grid total ≤ 180 GPU-h** (decision-memo change 1). If
> none does, the **pilot-budget trigger** fires. The trigger is pre-registered and automatic,
> but **the switch to the fallback (decision-memo §5) is the user's ruling**, recorded in the
> gate ledger (closure Q8, 2026-11-18), not an automatic consequence.

*Its last sentence changed after P0's outputs had been read* (`b2bffda`, docs batch 5 fix
round 2; 03 Flag 41; 99 §6.5 line 35; §15 part C). It used to read "fires and the project
switches to the fallback per decision-memo §5 — that outcome is also pre-registered, not a
judgment call". The user's answer to closure Q8, given before P0's outputs existed, is that
every fallback switch is the user's ruling; the edit brings 03 into line with it. The
candidates, their order and the test are unchanged.

**Its pre-freeze amendment, verbatim from 03 §6:**

> *Amended before the freeze by the user's degradation rule (2026-11-09, second checkpoint;
> the test and the order decided by the user on 2026-11-18; `05-experiments.md` G3;
> `07-mu-estimator.md` §8 item 13).* Two phrases of the rule above change meaning, and the
> A → B → C order does not change:
>
> - "keeps the re-budgeted whole-grid total ≤ 180 GPU-h" is 05 G3's **two-threshold test**:
>   (i) the training matrix (experiment-design §6 rows 1–14) ≤ 180 h **and** (ii) the
>   all-in projection (the matrix plus the LR sweeps and the fixed-horizon continuations)
>   ≤ 240 h. This supersedes fix round 1's reading, in which the all-in projection was
>   held to ≤ 180 h;
> - "if none does" now hands over to the next level of the degradation rule instead of
>   firing the trigger. The A → B → C search runs at L0 (3 tabular slots), then at L1 (one
>   tabular slot dropped), then at L2 (also the 2-point LR sweep). The pilot-budget trigger
>   fires only if no level has an SC candidate that passes both tests.
>
> The selection still reads timing only. SpeechCommands shrinks first: the rule nests SC
> inside each level, so SC is subsampled before a tabular slot is dropped. The user approved
> that order on 2026-11-18 (05 G3 says why).

**Why subsampling and not re-tokenizing.** Shrinking the sample count leaves the tokenizer,
and therefore the meaning of the μ prediction, unchanged; only estimation noise grows.
AudioMNIST always runs in full.

**The gate-3 record** (amendment 1): the chosen candidate, the measured s/epoch, the
projected block cost, the re-budgeted grid total, and the already-filed μ values of the chosen
candidate, marked as *the* audio predictions. After gate 3, re-tokenizing or re-subsampling
is prohibited, and any violation is a deviation reported in the paper.

---

## 12. Swap rules

### 12.1 The AudioMNIST licence-contingent swap rule (05 §4.2 item 8; 03 §2.2, Flags 6 and 35)

**The rule.** The licence is recorded at download. If it proves research-restrictive, AU-2
(`audiomnist`) is swapped for a pre-listed alternate under the standard logged-deviation
procedure. 03 Flag 6 named the candidates: SpokenArabicDigits as the nearest audio-adjacent
UEA option, or the SC 12-class view with its same-source caveat. The rule is written here so
that the swap could never look ad hoc.

**The recorded licence.** At download on 2026-11-18 the licence was **MIT**: the `LICENSE`
file of the fetched repository, © 2018 soerenab (03 Flag 35). MIT is not research-restrictive,
so **the swap rule does not trigger**. The user **confirmed** the recorded licence at the G1
checklist (§16.1 item 5; gate-ledger Entry 5). The dataset manifest `data/manifests/audiomnist.json`
(committed in `01973e7`) records:

| Field | Value |
|---|---|
| `source_repo` | `https://github.com/soerenab/AudioMNIST` |
| `source_commit` | `630d7dab4c040882834de6fa21baf9a60372accd` |
| `license_file` | `LICENSE` |
| `license_sha256` | `35b1c571b8ddbbe2887fecbc7169956f38e36d0da2863b812f8a2fda62d77583` |
| `retrieval_date` | 2026-11-18 |

**A tension between two rules, recorded and not resolved.** Flag 6's candidates conflict with
03 §1b.2's later analysis of audio replacements, which concludes that every audio replacement
is ill-posed. `sc11` is a view of SpeechCommands, so it would give the domain two views of one
dataset, and `spokenarabicdigits` is a time-series row. Under §1b.2, losing an audio dataset
leaves the domain with one dataset and fires the pilot-budget trigger. Because the licence is
MIT and the user confirmed it, neither rule applies.

### 12.2 The alternates swap rule (03 §1b.2; 05 G2, G3)

*The TAB ID rule is a user decision (2026-11-18, G1 checklist; §16.1 item 1; gate-ledger
Entry 5), originally an executor pin (fix round 2). 05 G3's label "executor pin, confirmed by
the user at G1" means the same.*

- **The replacement order.** The row order of §4.2 is the replacement order within a domain.
  A primary is replaced only in the two cases below, and only by the next alternate of its
  domain, in that order, that is not itself excluded.
- **A download or parse failure** (gate 2). This applies in every domain, but audio has no
  eligible replacement: `sc35b` and `sc35c` may be chosen only by §11's rule; `sc11` shares
  `sc35`'s clips, so a failure of `sc35` takes it down too; and `audiomnist` has no alternate of
  its own. An audio failure therefore leaves one audio dataset, which breaks "≥ 2 datasets per
  domain", and the pilot-budget trigger fires (DM §5 trigger 2).
- **The TAB ID rule** (gate 3, tabular rows only). The three tabular primaries (`adult`,
  `helena`, `jannis`) stand unless one is **infeasible**: the gate-3 budget test fails even
  in the cheapest grid that can contain it (L2-C, with that slot and the cheapest other
  tabular primary). Its replacement is `higgs`, then `aloi`, each with its own P1-style timing
  run (b1, `jepa`, seed 0, ≤ 30 epochs, charged to the reserve). A tabular alternate swapped
  in also gets a timing pass over all three families before its time-cap is computed, because
  the cap averages the three families' epoch times (executor reading R-g, for user
  confirmation at G1, §16.4). An alternate that is itself infeasible, or exceeds the VRAM
  envelope (below), is skipped. If none remains, the primary
  is dropped, and that drop counts as the degradation rule's L1 drop. If fewer than two
  feasible tabular rows remain, the pilot-budget trigger fires. Three precisions, all from 05
  G3:
  - *The VRAM envelope* is the **measured peak allocated memory ≤ 3.3 GiB at the micro-batch
    fixed at G3** (`research/constraints.md`; 02 §1.2), not a token count (A12).
  - *A timing run that fails* for a reason other than download or parse is handled by cause:
    OOM even at micro-batch 64, or a crash that recurs on one re-run, makes the slot
    infeasible; a non-finite loss does not, because the s/epoch measured before it stands
    (A12).
  - *A tabular slot whose time-capped epoch count is below 50* is infeasible (user decision,
    closure Q7).
- **Every swap is an amendment** (§2) and is logged as a deviation, as ED §1 requires. Every
  row the rule can select already has its μ, its controls and its H2 prediction filed here,
  and its θ\* is the frozen value of its domain (§6.1).

**How G3 projects** (05 G3; user decision, closure Q7, unless marked). Every figure G3 tests
is projected from P1's measured rates, never from planning rates:

- **What P1 measures** (05 P1; ≈ 10.4 GPU-h plus ≈ 5.2 GPU-h for the full-protocol pass, all
  estimates). The 8 B1/`jepa` timing runs measure the full protocol (validation, snapshots and
  checkpoint writes inside the timed loop; no plateau stop). Every other (backbone × slot ×
  arm) combination gets one short timed run, the **shape pass**: 40 runs of 200 optimizer
  steps, each followed by one validation, one snapshot and one checkpoint write, ≈ 1.8 GPU-h.
  Each slot gets one **Arm S plateau pilot** (`b1`, `sup`, seed 0, its planned epoch cap or
  time-cap as the ceiling), ≈ 2.2 GPU-h for the 8. The +5.2 GPU-h is 1.2 (validation in the
  timing runs) + 1.8 + 2.2. The shape pass and the pilots are **controller pins** written from
  the closure register's budget assumptions (§16.4 item 17); the full-protocol pass itself is
  the user's Q7 decision.

- **Arm P is projected at its epoch cap**, not at a plateau. That is also the horizon of seed
  0's fixed-horizon run, so the continuation adds no separate cost. Arm S, B2 and B3 are
  projected from P1's full-protocol pass, and Arm S from its measured plateau epoch.
- **An Arm S pilot that reaches its ceiling without a plateau stop** is projected at **100% of
  cap_S** for that slot, and tabular Arm S pilots use the time-cap computed first (executor
  reading R-c, for user confirmation at G1, §16.4). *Why:* a censored pilot says only that S
  would use at least its ceiling, so the conservative projection is the whole cap.
- **The thermal discount** D = (median throughput over minutes 40–60 of P1's 1 h re-bench) ÷
  (median over minutes 0–5), capped at 1; projected time = measured per-epoch time ÷ D (A14).
  A family whose full-protocol timing pass runs ≥ 40 min uses its own late-window throughput
  instead (A14; a controller pin from the closure register, not a user decision).
- **The tabular time-cap** divides 1.6 GPU-h by the **same projected epoch time G3 uses**
  (measured ÷ D), so row 10 projects to about 1.6 h per run at any D (executor reading R-b,
  for user confirmation at G1, §16.4).
- **Validation runs as written**: every epoch, on the full validation split. Its cost, about
  16–26% of an Arm P epoch (29–46% on AudioMNIST; an estimate), is inside the projected rows.

The user's Q7 decision, as glossed on ED's budget rows:

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q7):** three readings of budget text.
> 1. *Row 10 (line 329), "pilot-fixed … ~1.6 h".* The tabular epoch cap is a rule:
>    floor(1.6 GPU-h ÷ the mean, over the three backbone families, of the dataset's measured
>    full-protocol epoch time, validation included). All families of a dataset get the same
>    epoch count. A cap below 50 epochs makes the slot infeasible, and the TAB ID rule then
>    swaps it. This is the row's own "~1.6 h" per run, turned into a rule, and the row's
>    43.0 h holds in every case. (`02-training.md` §1.2.)
> 2. *Reserve item (b) (line 379), the fixed-horizon continuations.* Rows are projected at
>    the epoch cap, so seed 0's run to H_fix = cap is already in the row, and the
>    continuations add 0 GPU-h. (The 5–8 GPU-h in the paragraph above is superseded.)
> 3. *The projection.* The gate-3 projection counts Arm P at its epoch cap, test (ii) counts
>    every GPU-h spent including reserve spent before G3, and validation runs as written
>    (every epoch, full validation split, no subset). The closure register's estimate
>    puts the plan at about 175 h matrix and 202 h all-in with SpeechCommands at 50%. That
>    is an estimate, and G3 decides from measured rates.

**The degradation rule** that the budget test feeds (05 G3; ledger Entry 3). Who ruled what is
stated per part, because the parts have different provenance:

- **The budget test** (the user, 2026-11-18). G3 passes iff (i) the projected training matrix
  (ED §6 rows 1–14) ≤ 180 h **and** (ii) the all-in projection (the matrix plus the LR sweeps
  and the fixed-horizon continuations) ≤ 240 h. Test (ii) counts **every GPU-h spent**, the
  reserve spent before G3 included (user decision, closure Q7). P1 spend (the P1 additions,
  smoke-test debugging and alternate timing runs, all inside rows 1–3 at their spent values)
  is **counted once, inside test (i)**: test (ii) adds only the sweeps and the continuations on
  top of (i)'s total (executor reading R-f, for user confirmation at G1, §16.4; 05 G3). So no
  GPU-h is counted twice, and none spent before G3 escapes test (ii).
- **The levels** (the user, 2026-11-09; L2 approved 2026-11-18). L0: as planned, 3 tabular
  slots and the 3-point sweep {3e-4, 1e-3, 3e-3}. L1: one tabular slot dropped, leaving 2.
  L2: L1 plus the 2-point sweep {3e-4, 1e-3} for every cell and both arms.
- **Which slot L1 drops** (an executor pin, accepted by the controller; not a user ruling;
  05 G3, RQ §1 gloss of 2026-11-18). The tabular slot with the **highest slot cost**: the sum of
  the projected GPU-h of every run it would add (its P5 pretrain and scratch runs, its sweep
  runs, its continuations). Ties go to the slug first in byte order. Why the costliest: it
  frees the most budget per lost cell, and its cost comes from timing alone.
- **The order** (the user, 2026-11-18). SC nests inside each level: L0-A, L0-B, L0-C, L1-A,
  L1-B, L1-C, L2-A, L2-B, L2-C, and G3 takes the first combination that passes both tests.
  Subsampling SC keeps every cell, while dropping a slot loses three.
- **The sweep cut, independent of the level** (05 §5.3, 05 G3 step 3). If the measured
  3-point sweep estimate **for L0-A (the full grid, before any cut), computed once at G3**,
  exceeds 25 h, the 2-point sweep applies at every level (A04: each combination has a different
  sweep cost, so a per-combination comparison could give different answers). L2 can therefore
  change G3's choice only if the sweep is ≤ 25 h and the continuations exceed about 35 h, and
  then it saves at most 8.3 h (ledger Entry 4). By 02 §4.2's own formula the 3-point sweep is
  ≈ 43–48 GPU-h at planning rates, for Arm S using 80% to 100% of cap_S (the 2-point sweep is
  ≈ 29–32 GPU-h; estimates, 05 §5.3; closure register A03), so the 2-point grid is the one that
  applies at planning rates.
- **If no combination passes both tests**, the pilot-budget trigger fires (DM §5 trigger 2),
  and the switch to the fallback is the user's ruling (user decision, closure Q8, below).
- **If the user refuses amendment 1** at G3, G3 applies the next combination of the rule
  instead, and nothing else changes (executor reading R-e, for user confirmation at G1,
  §16.4).

The rule reads pilot timing (and VRAM, for the TAB ID rule) only, and its outcome is frozen at
gate 3 as part of amendment 1. The G3 record lists (i) and (ii) for every combination tried,
the slot costs, any TAB swap, the chosen combination, the dropped slug if any, the sweep grid,
and every domain whose filed predictions over its post-G3 grid cells are all one class (05 G3
step 6).

**The current estimate** (05 G3 "The corrected estimate"; closure register §4, `budget.py`
scenario H; every figure a planning estimate, not a measurement). Counting what the training
spec already requires (Arm P validation ≈ +28 h, range +23 to +36; Arm S validation ≈ +1.3 h;
the P1 additions ≈ +5.2 h; eval ≈ 3.6 h with linear and kNN fits on the CPU; the tabular
time-cap fixing row 10 at ≈ 43.0 h; the sweep at the 2-point grid, ≈ 32 h for L0-A, whose
3-point estimate of ≈ 48 h is what triggers the 25 h rule, and ≈ 26.7 h at L0-B; continuations
0 h):

| Combination | matrix (i), ≤ 180 h | all-in (ii), ≤ 240 h |
|---|---|---|
| L0-A | ≈ 201.3 ✗ | ≈ 233.5 ✓ |
| L0-B | ≈ 175.1 ✓ | ≈ 201.8 ✓ |
| L0-C | ≈ 162.0 ✓ | ≈ 185.9 ✓ |
| L1-A | ≈ 183.2 ✗ | ≈ 210.6 ✓ |
| L1-B | ≈ 157.0 ✓ | ≈ 178.9 ✓ |
| L1-C | ≈ 143.9 ✓ | ≈ 163.0 ✓ |
| L2-A, L2-B, L2-C | = L1-A, L1-B, L1-C | = L1-A, L1-B, L1-C |

The rule picks **L0-B** (SC at 50%, 3 tabular slots, 2-point sweep): ≈ 4.9 h of headroom to
180, ≈ 38 h to 240 and ≈ 98 h to 300. Test (i) binds. The ≈ 38 h is also the reserve:
05 now states it as "240 h − the all-in projection" instead of the older fixed "63 h". If B2
and B3 cost about 1.25× B1 the choice moves to L0-C; at about 1.5×, or if Arm S uses half its
cap_S, to L1-C (drop `jannis`, SC-C); if Arm S trains to its full cap_S, no combination passes
(the closest, L2-C, is ≈ 223.3 / 242.4 h) and the pilot-budget trigger fires. That last case is why P1 measures the full protocol and
runs one Arm S plateau pilot per slot. The planning-rate table of fix round 1 (L0-A at 176.9 h
matrix, 196.9–204.9 h all-in) predates the closure register and is superseded.

**After G3: the phase gates and the late trigger** (05 §5.5 item 4, §8.2; user decision,
closure Q8). At each later phase gate, a projection above 240 h activates the degradation
ladder (05 §5.6). If the projection still exceeds 240 h after the full ladder, the grid
**finishes if the projection is ≤ 300 h**, and the breach of the 240 h working cap is
disclosed in the ledger and the paper. Above 300 h the grid stops and the user rules. **Every
fallback switch is the user's ruling**: the triggers fire on their own conditions, but the
switch is never automatic. The two user-decision glosses follow, the DM one with the later
one-line gloss that corrects its section reference:

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q8):** on §4.3 "Switch to the fallback if any of these fires" (line 363). Every
> fallback switch is the **user's ruling**, recorded in the gate ledger. The triggers fire
> automatically, but the switch does not. This resolves the disagreement with
> `05-experiments.md`, which already called it the user's call. The late-trigger reading is
> in the `research/constraints.md` gloss (a phase-gate projection over 240 h is finished if
> it is ≤ 300 h; above 300 h the grid stops and the user rules). Record: closure register
> A64.

> **Gloss (pre-freeze closure, 2026-11-18, correction to the gloss above):** the line
> "Switch to the fallback if any of these fires" is in **§5** (Fallback and switch
> triggers), not §4.3 as the gloss above says. The content of that gloss is unchanged.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q8):** on the "≤ 300 GPU-hours …
> leave ≥ 20% margin" line (line 30). A late phase-gate projection above the 240 h working
> cap, made after the full degradation ladder has been applied, **finishes the grid if it
> is ≤ 300 h**, and the breach of the 240 h cap is disclosed. That spends the 20% margin
> only in that case. Above 300 h the grid stops and the user rules. Up to about 60 GPU-h
> beyond 240 can be spent this way (estimate). This is a user decision, not an executor
> reading. The 300 h budget itself is unchanged.

**The ladder at later phase gates** (05 §5.6, frozen at G3), in order: (1) drop the P6 anchor's
`b3` cell (about −15 h); (2) drop the attentive-probe deltas (≈ −1.5–3.5 GPU-h, an estimate);
(3) drop the fixed-horizon re-reads, so seed 0 stops at its plateau like seeds 1–2 (saves its
continuation and 26 probe sets); (4) skip the optional held-out confirmation. Never cuttable:
seeds (3/5/3 floors), arms, any of the 3 domains, ≥ 2 datasets per domain, mediator logging,
the retrieval audit. The ladder carries **no SC item**: an earlier item 4, "switch SC to the
pre-listed subsample variant", was deleted, because re-subsampling SC after gate 3 is
prohibited (§11) (A06, an executor pin; the user sees it at G1, §16.4).

---

## 13. The scope risk of the init-time μ, and the pipeline trigger (07 D9)

**The rule.** μ is evaluated **at initialisation**: the predictor side comes from the D6
draws, and the data side does not depend on time. μ after predictor equilibration is not
pre-registered and not computed, because the binding question says "computed on CPU before
any training" and an equilibrated μ would need training.

**The scope risk, stated and not resolved.** Three facts constrain what the init-time μ can
claim:

1. **The paper does not claim the init-time μ for images.** "the initialisation-time
   quantity is null on images" (arXiv:2610.02344, K.2). The paper measures the image mediator
   after predictor equilibration, not at initialisation (§7 of the paper). Our CIFAR anchor
   and the G2 smoke test therefore rest on a quantity the paper does not validate for images.
2. **Our narrow predictors at std 0.02 put the count near saturation at init for flat
   spectra.** t_min = p_tgt/s_max is ≈ 3.2 (B1), 3.9 (B2) and 1.9 (B3) at p_tgt = 0.5, so
   every data mode with r_k ≳ 0.26–0.52 is unstable against every predictor mode. Upstream's
   ViT-S/4 predictor at its p_tgt = 0.15 has t_min < 1. On synthetic spectra the count is
   saturated or within 0.0015 of it for λᵢ ∝ i^-0.5, near-saturated (≥ 0.765) for i^-1, and
   well inside (0.06–0.99) for i^-2 (07 Appendix A). Near saturation the count is essentially
   n_valid_data · L_valid: it then measures **dimensions** (the data's mode count times the
   predictor width), not stability, and would rank cells by N and d_pred.
3. **The paper's equilibrium predictor scale is O(1)** (I.8: λ_max(W_pᵀW_p) ≈ 0.8–1.1),
   about 12× (B3) to 65× (B2) our init s_max². A post-equilibration μ would be far less
   saturated.

The I.8 readout (`*_eq` columns) shows how much of each count is the init scale: it rescales
each draw's s to s_max = 1. It is report-only and never enters the trigger, the smoke pair,
θ\* or any hypothesis test.

**The pipeline trigger** (DM §5 trigger 3, as ruled by the user on 2026-11-09; 07 §8 item 2).

- A primary cell is **saturated** iff its `frac_unstable` ≥ 0.99, on the unrounded float64
  64-draw mean.
- A primary cell is **zero** iff its `unstable_count` == 0, which happens iff every draw's
  count is 0.
- The trigger **fires iff all 24 primary cells are saturated, or all 24 are zero.** Nothing
  else fires it: not 23 of 24, and not a grid split between saturated and zero cells.
- G1 reads `trigger_fires` in `prereg/mu-v1/degeneracy_report.json`. If it is true, P0 stops,
  the ledger gets a trigger record, and the switch to the fallback question is the user's call
  (plan Task 14 Step 7). Either way, the distribution of counts is reported before the freeze
  (§7).
- At the D6 init the zero branch is unreachable (every primary cell has |U| ≥ L_valid in
  every draw), and the saturation branch is reachable: 58 of 07 Appendix A's 108 synthetic
  cells are at `frac_unstable` ≥ 0.99.

**What P0 found** (`prereg/mu-v1/degeneracy_report.json`; 07 D9 "P0 observed"):

- `trigger_fires` = **false**. `n_saturated` = 10 of 24, `n_zero` = 0.
- `saturated_cells`: `audiomnist__b1`, `audiomnist__b2`, `audiomnist__b3`, `elecdev__b1`,
  `elecdev__b2`, `elecdev__b3`, `forda__b2`, `sc35__b1`, `sc35__b2`, `sc35__b3`. Scope risk 2
  applies to them: their counts are essentially `n_modes` (§7). It touches every audio cell,
  one time-series dataset in full and one cell of another, and no tabular cell (the tabular
  maximum is 0.9897).
- The trigger does not fire, so P0 went on to file, and the freeze proceeds.

**The user's P0 decision** (2026-11-18, after reading P0's outputs; 07 D9; §16.3). Freeze as
filed, and disclose. No hypothesis, threshold, θ\*, control or prediction changes, and
`frac_unstable_eq` is an exploratory secondary (§10.6). *Why freeze rather than change μ:*
any change made after seeing the counts would be a μ chosen with knowledge of how it ranks the
cells, which is exactly what a pre-registration exists to prevent. The honest course is to
freeze the quantity the question named and to report, as here, that at the D6 init it is
close to a dimension count.

---

## 14. Environment

- **Machine.** One laptop: a 12th Gen Intel Core i7-12700H CPU, running Linux 6.18.63_1 on
  x86_64 (`lscpu`, `uname -srm`, 2026-11-18). The μ pipeline runs on the CPU only. The GPU
  (RTX 3050, 4 GB) is not used by anything this document freezes.
- **Python** 3.12.12 (`requires-python = "==3.12.*"`), in the project's `uv` virtual
  environment, built with `uv sync --frozen`.
- **The libraries the μ pipeline imports** (versions as locked and as reported by the
  interpreter on 2026-11-18): numpy 2.3.5, scipy 1.17.1, pyyaml 6.0.3, threadpoolctl 3.8.0.
  These four are the closure's only third-party imports (an `ast` walk of the 21 files, §3,
  2026-11-18). threadpoolctl reports one BLAS, OpenBLAS 0.3.30, which `predict.py` limits to
  one thread. No file of the closure imports torch or scikit-learn, so no GPU library is on
  μ's numerical path (06 §6.1).
- **Everything else** in the environment (torch 2.15.0+cu132, torchaudio, torchvision,
  scikit-learn, aeon, pandas and the rest) is pinned by `uv.lock` and used by the data loaders
  and the training code, not by μ. The data loaders' output is pinned by its hashes (§3).
- **The scope of the determinism claim** (06 §6.1): bit-identical across invocations and
  across `uv sync --frozen` rebuilds **on this machine**. Another BLAS build or CPU may differ
  in the last bits.

**The lock file and the BLAS, measured on the freeze candidate** (§0, "Placeholders";
2026-11-18, 18:33Z laptop clock, HEAD `f21e44b` with round 3's edits in the working tree; no
later commit changes a certified byte, §0).
The same values appear at P0, whose log `docs/audits/p0/p0-run-2026-11-18.log` prints the
interpreter and library versions, the `uv.lock` hash and the BLAS line:

```text
34a206935d75dadcb8759427d6e91991b23a50318d822fbd2f407967374133ee  uv.lock
```

- `uv run --frozen python -I -c "import sys, numpy, scipy, yaml, threadpoolctl; …"` prints
  `3.12.12 2.3.5 1.17.1 6.0.3 3.8.0`.
- threadpoolctl finds one BLAS: OpenBLAS 0.3.30, the file
  `numpy.libs/libscipy_openblas64_-fdde5778.so` (numpy's bundled scipy-openblas build),
  **architecture Haswell**, **threading layer pthreads**, with 20 threads available before
  `predict.py` limits it to one. (P0's log prints the version, the thread count and the
  file; the architecture and threading layer are from this re-run and the final whole-branch
  review, 99 §6.5 line 36.)
- `uv.lock` has not changed since P0 (`git diff 81a9bec HEAD -- uv.lock` is empty; §3).

**What else bit-identity depends on** (disclosed from the final whole-branch review, 99 §6.5
line 36, which found no Critical issue and nothing that changes a filed number):

- *The variables the frozen code pins, and the ones it does not.* `predict.py` hard-sets
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before numpy loads
  (`predict.py:110–112`): the thread counts only. It does not pin the BLAS kernel choice or
  numpy's CPU dispatch. OpenBLAS picks its kernels for the detected core (Haswell here) unless
  `OPENBLAS_CORETYPE` overrides it, and numpy's SIMD dispatch can be narrowed by
  `NPY_DISABLE_CPU_FEATURES`; either could change the last bits of a float. In the harness shell that
  ran P0, `OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`, `OMP_*` and `MKL_*` were all unset
  when the controller checked it afterwards (2026-11-18, after the final review); P0's log
  records versions, the BLAS line and the `uv.lock` hash, but no environment variables. The freeze-candidate shell above had none of them set either. So
  every future `verify` runs under `env -i` with only the pinned variables (06 §2.1; §2 step 4
  here).
- *The lock file certifies bytes, not the installed environment.* The manifest hashes
  `uv.lock`; nothing in it proves what is installed in `.venv`. P0 ran under
  `uv run --frozen`, which syncs `.venv` to the lock before running, so P0's libraries were
  the locked ones (the versions above, printed by P0's own log). A skeptic must therefore use
  `uv sync --frozen` and `uv run --frozen` (§2), never a bare `python`.
- *What 06 now requires of Phase 2* (`0fba623`; §15 part C): a preflight that compares the
  installed versions of numpy, scipy, threadpoolctl, pyyaml, torch and scikit-learn with
  `uv.lock` and refuses to start on a mismatch (06 §7.3, "check 1"); `uv run --frozen` for
  every μ or `verify` call; no import of `jepa_mu.mu.predict` by Phase-2 code, because
  importing it pins the thread counts for the whole process (with a test); and `env -i` plus
  the pinned variables for every future `verify`.

---

## 15. Pre-freeze deviations log

**What belongs here.** Every place where the frozen pipeline, its inputs or its rules differ
from what a binding file, a spec, the upstream code or the plan said earlier, and every rule a
user decision changed before the freeze. Each entry gives a one-line reason and a pointer to the
full record ("99 §6.5 line n" is the adjudication). Parts A and B were made **before P0's
outputs existed** (P0's `predict` started at 14:25:58Z and wrote its outputs from 14:42:01Z),
except where a row says otherwise. Part C lists every change made after that point, with what
had been observed when it was made.

### A. Found while implementing the data layer, the μ core and its tooling (before P0's outputs existed)

| # | What changed | Why (one line) | Record | Effect on filed μ |
|---|---|---|---|---|
| A1 | The anchor's p_tgt: the specs quoted the oracle's ≈ 0.4353. The exact expectation is **0.428373**, and P0 files the pinned 1,024-draw stream's **0.42589** | The Task 5 review derived it analytically; the oracle's 40-batch estimate was +1.4 SD high | 07 Flag 33; 03 Flag 36; 99 §6.5 line 12 | Quoted numbers only; p_tgt stays "realized, computed at P0". 07 D13's band edges move 1.6–2.2% |
| A2 | The time-series span length: "mean span 4" is Geometric(p = 1/4) truncated to [1, 8] **by conditioning**; realized mean ≈ 3.11 | The binding text was ambiguous; the controller's reading of Task 5's flag, **confirmed by the user at G1** | 01 §3.2, Flag 19; ED §2 gloss; 99 §6.5 line 11; gate-ledger Entry 5 | Defines every TS row's mask |
| A3 | CIFAR-100 and SpeechCommands are downloaded by stdlib `fetch_url` + `tarfile`, not by torchvision or the `SPEECHCOMMANDS` class | Resumable downloads on a slow link; the bytes are the same, against pinned sha256s | 03 Flag 29; 06 Flag 10; 99 §6.5 line 2 | None: same bytes |
| A4 | ALOI's target is re-read from the cached ARFF and cross-checked against sklearn's `y` | sklearn 1.9.1 leaves class-0 targets uninitialised on the sparse ARFF path | 03 §2.3, Flag 28; 99 §6.5 line 1 | None: labels only, and μ reads no labels |
| A5 | R6: tabular category codes follow the **declared** OpenML order, not pandas' sorted observed order | The observed order depends on which rows are present, so it could renumber a μ input | 03 R6, Flag 30; 99 §6.5 line 3 | Fixes Adult's one-hot slot assignment; fixed before any manifest was committed |
| A6 | The raw-hash scope for OpenML rows: the decompressed ARFF plus a canonical projection of the data-defining metadata; qualities excluded | Publisher-editable metadata must not force an alternate-slot event on a fresh checkout | 03 Flag 31; 06 Flag 11; 99 §6.5 line 4 | None: integrity-check scope only |
| A7 | That metadata projection gains `format` and `is_row_identifier` | Both fields define the data; found in the data-helper review (`89b2ad3`) | 03 §8.2 check 1, Flag 37; 99 §6.5 line 24 | None on arrays. `metadata_projection_sha256` changed for **every OpenML row**; the committed manifests (`01973e7`) carry the new values |
| A8 | The time-series fetch path: Zenodo record → `fetch_url` → size and md5 → parse both splits; aeon parses only | aeon 1.6.0's downloader truncated 5 of 9 datasets without an error | 03 Flag 33; 06 Flag 12; 99 §6.5 line 7 | None on correct bytes; prevented truncated inputs |
| A9 | MelbournePedestrian's two ragged test series are NaN-padded and filled by R4a; the z-norm is pinned as (x − mean)/(std + 1e-8), ddof 0 | Found at the first fetch; the controller's rulings | 03 R4a step 5, Flag 34; 99 §6.5 line 8 | None: test rows only; the z-norm pin is a μ input fixed before P0 |
| A10 | Tabular token order: numeric columns, then categorical, each in manifest order | 01's "dataset-manifest column order" needed an exact reading | 01 Flag 18; 99 §6.5 line 6 | None: μ is invariant to a consistent token permutation |
| A11 | C3: the estimator is quoted from arXiv:2606.03338 with every free choice pinned (P1–P13); **m filed always, d only when m < 1; H5 ranks C3 by m**; the CSV gains its 31st column `c3_mst_slope` | Outliers give m ≥ 1 seed-dependently, so the first version's "raise at m ≥ 1" was wrong | 04 §6.1, §7.5, Flag 11; 07 Flag 37; 99 §6.5 lines 13, 23 | Control values only; no μ value |
| A12 | C3 averages **R = 8** subsamples per size n < N (the full set once at n = N), fitting the per-size mean of ln L: the one deliberate deviation from the paper's Algorithm 1 (controller ruling; commit `18c5eda`) | One draw per size left C3 with a seed CV of up to 16%, a strawman control for H5 | 04 §6.1 P5, Flag 12; 99 §6.5 line 14 | Control values only; about 4× C3's CPU, 0 GPU-h |
| A13 | The frozen set is the **computed import closure** (§3), not "`mu/` plus the tokenizer and mask files" | `models/recipes.py` turns the hashed YAML into μ's d_fam, pred_dim and std | 01 §6.6 item 7, Flag 24; 05 §4.2 item 1; 99 §6.5 line 19 | None on values; plan Task 15 Step 3's hand list is superseded (§19) |
| A14 | **The reader ruling.** μ reads its inputs through the frozen `jepa_mu.mu.reader` (numpy and the standard library only), not through `jepa_mu.data.registry`. The registry, `splits` and scikit-learn leave the frozen set (22 → 21 files); the preprocessing is pinned through the manifests' `prep_version` and `processed_sha256` (§3) (controller ruling, Task 13 fix round 1; commit `71d63f4`) | With the registry frozen, every later data-layer fix would fail Phase 2's `verify --hash-only`, and its code adds nothing the manifest hashes do not already pin | 99 §6.5 line 26; 03 §7; 06 §2 | None on values: the reader mirrors the registry's read path, checked by `test_reader_mirrors_registry` |
| A15 | **`verify.py`'s manifest check is extended** (controller ruling, Task 13 fix round 2). MANIFEST-v1 must list every `frozen_paths()` file **and** `data/manifests/*.json`, `uv.lock`, `prereg/predictions-v1.csv`, `prereg/recipes-v1.csv` and every file under `prereg/mu-v1/`; a file in that set that the manifest omits is `UNLISTED` (§19) | Review r1 found that `--hash-only` never checked that the outputs, the dataset manifests or `uv.lock` were listed | §19; review r1 (controller ruling) | None on values. `verify.py` is frozen, so the change must land before the freeze |
| A16 | n_modes and n_excluded count (k, ℓ) pairs; `side_ablations` takes the grid explicitly, with a pinned geometric-mean order that raises on non-positive input; `degeneracy_report`'s `n_expected` is fixture-only | Readings the specs left loose, pinned by the controller after the Task 11 review | 07 Flags 34–36; 99 §6.5 lines 20–22 | Defines two report-only columns and C4, C5 and T_b's evaluation order; no other value |
| A17 | Input-stage pins outside μ: learned tables `trunc_normal_(0.02, ±2)`; a channel embedding for every multichannel TS row; the tabular per-token Linear keeps its bias; built parameter counts; `recipes-v1.csv` has no Arm-S head column | Executor pins and controller rulings after Task 10 | 01 §4.2, §8, Flags 20–21; 02 §1.8; 99 §6.5 lines 15–16 | None: μ reads only `init.pred_proj` |
| A18 | B2's 1D convolution runs over the flat token sequence, across a channel boundary (PenDigits tokens 7 → 8 share a kernel window) | Every family consumes the same tokenizer output, and dilation 8 over 16 tokens spans the channels anyway | 01 §4.5, Flag 22; 99 §6.5 line 17 | None: μ does not see the trunk |
| A19 | The predictor's final LayerNorm before `out_proj` is pinned in all three families (the I-JEPA and upstream convention) | The predictor tables left it unstated | 01 §4.4–§4.6, Flag 17; 99 §6.4 line 29 | None: μ reads W_out·W_in. It is why a smoke run's realized output scale is ≈ g, not g² (07 D6) |
| A20 | The init gain g multiplies `in_proj` and `out_proj` only, a stated deviation from upstream's tabular code | Keeps the trained init equal to the μ record | 07 D6, D13, Flag 22; 99 §6.4 line 13 | Defines the ten init-gain rows |
| A21 | The predictor dims and depths are binding; ED §3's approximate predictor parameter counts were wrong | The counts did not match the stated depth and dim | 01 Flag 1 | Defines μ's predictor side as stated |
| A22 | The GPU benchmark's network differed from the pinned B1 (ReLU, no final LayerNorm) | Found when building the models | 01 §4.4, Flag 23; 99 §6.5 line 18 | None on μ; the compute envelope is not re-derived |
| A23 | `verify.py`'s dynamic-import guard is widened to the names `__import__`, `exec`, `eval`, `compile` and `__builtins__`, the attributes `__import__` and `import_module`, and the modules `importlib`, `runpy` and `builtins`; a missing manifest is one `MISSING` line (controller rulings, Task 13 fix rounds 2–3; commits `a2216a5`, `81a9bec`) | The scoped re-review found that the first guard missed attribute `__import__` and `compile`, so a dynamic import could escape the computed closure | §3; progress record (Task 13 rounds 2–3) | None on values; the fixture's golden outputs are unchanged |
| A24 | The 66 class A pins of the pre-freeze closure register (A01–A66) are written into the specs, by owner (register §3): 05 (A01–A14), 02 (A15–A36), 04 (A37–A53), 06 (A54), 07 (A55), 99 (A56), the marked glosses on RQ, ED and DM (A57–A64), this document (A65) and the ledger (A66, applied through Entry 6 instead). The register was committed at 14:34:18Z and the spec commits landed 14:36:00–14:38:43Z (`71bc3ef`, `9199377`, `7f1349a`, `f21756e`), **during** P0's `predict` and before any output existed. **Exception:** A38's and A55's 05 halves landed later, in `e078d6e` (16:10:25Z), after the outputs had been read (part C, C6) | The register's audits found places where two careful implementers would write different code; each pin fixes one before the freeze | closure register §3; 99 §6.5 lines 32–34; §10.7 here | None on μ: no pin touches the frozen set. They fix how benefit will be measured and scored |
| A25 | Clean-room re-implementations checked the estimator, the tokenizers and the masks against production, from the specs alone (§18) | Independent evidence that the frozen code computes what the specs say | `docs/audits/cleanroom-*.md`; 99 §6.5 lines 27, 29, 31 | None: no production defect; only spec wording was clarified (07 Flag 38; 01 Flags 26–27; 03 Flags 39–40; 04 Flag 15) |

### A′. The estimator's deviation register (07 §5), summarized

07 §5 records where the estimator departs from upstream's `compute_mu_at_init`
(`image/src/mu_utils.py` at `3176215b2d16`) and from the plan's recommended defaults. The full
table, with the oracle check of each item, is 07 §5.

| # | Upstream or plan default | The frozen estimator | Why |
|---|---|---|---|
| V1 | γ and σ product lists sorted independently, then divided | eigenvector pairing, μ_kℓ = r_k·t_ℓ (D1) | the paper's validated form (Eq. 51); A.4 says sorting miscounts |
| V2 | embedded tokens with positional embedding, pooled over positions | raw tokens flattened over positions (D2) | Eq. 1–2; a family-independent data side |
| V3 | a scalar Bernoulli mask, p = mean(enc_mask_scale) | the exact moments of the real mask distribution (D3) | Eq. 2's definition |
| V4 | singular values of Σ_X1, sorted | Rayleigh quotients c_k on Σ₁₁'s eigenvectors (D4) | pairing (A.4) |
| V5 | p_tgt = 1 − context_ratio | the realized mean target fraction (D5) | M̄₂ = E[M₂] under our token convention |
| V6 | an absolute 1e-12 cut on the product | a relative 1e-12 cut per factor (D7) | scale invariance |
| V7 | a single model init | the mean over a 64-draw ensemble (D8) | 01 §6.3 |
| V8 | batch 128, 30 batches of the train loader | n = min(n_train, 20,000) with `rng(0)`; the anchor's masks from 1,024 independent batches of 256 (D3) | Monte-Carlo error |
| V9 | float32 moments, float64 solvers | float64 throughout | determinism |
| V10 | `n_learning`, `frac_learning`, μ quantiles | `unstable_count` and the pre-listed secondaries (D1, D8) | the binding statistic |
| P-a | anchor enc mask scale (0.85, 1.0) | (0.8, 0.9) | the paper's runs (`run.sh:35`); identical at 8×8 |
| P-b | round 0's 1,024 draws as 4 consecutive anchor batches | 1,024 independent batches, first sample of each; a fresh `rng(12345)` per row (confirmed by the user, 2026-11-09) | batch-level Monte-Carlo error; 07 Flag 16, §8 item 8 |
| P-c | the anchor's p_tgt by upstream's convention (0.15) | the realized target-union fraction ≈ 0.428 (A1) | consistency with D3; 07 §8 item 4 |
| P-d | `r_tight_tilde` as a secondary (round 0) | report-only | ED §2 pre-lists only max μ and fraction μ > 1 |
| P-e | c_k = v_kᵀΣ_X1v_k | the same, plus the absolute value and a filed `n_negative_c` | Eq. 51 |

07 §5.2's other rows (upstream's sorted count filed report-only, the init-gain smoke pair, the
trigger's reading, C2 on `lam_centred`) are user rulings and appear in part B as B2, B4, B3 and
B6. None of the A′ rows is new: each was fixed in 07 before any μ value on real data existed.
07 §5.1's last column says on which oracle fixture each V row vanishes, so that the oracle
comparison isolates it (07 §6).

### B. Rulings that changed the reading of a binding text (before P0, except B14)

The "Ruled by" column separates the user's rulings from the controller's and from decisions the
specs derived. Only the user's rulings change a binding file, and they do so through marked
glosses.

| # | Ruling | Ruled by | Record |
|---|---|---|---|
| B1 | μ is specified from the paper's equations; upstream code is a test oracle, never copied | the user, 2026-11-09 | ED §2 gloss; 07 D14, §8 item 6 |
| B2 | The paired count stays primary; upstream's sorted count is filed report-only on the anchor row | the user, 2026-11-09 | 07 D1, §8 items 3, 14 |
| B3 | The pipeline trigger's reading: saturated iff `frac_unstable` ≥ 0.99, zero iff the count is 0, fires only if all 24 cells are one or the other | the user, 2026-11-09 | 07 D9, §8 item 2; DM §5 gloss |
| B4 | The G2 smoke pair varies the predictor init gain (option B); the mask-ratio grid is report-only | the user, 2026-11-09 | 07 D13, §8 item 1; 99 §6.4 line 1 |
| B5 | θ\* is in `frac_unstable` units, then the per-domain median with `>=`, single-stage, replacing θ\* = 0 (§6.1). 05 §4.2 item 4 still carries the superseded two-stage text, marked superseded | the user, 2026-11-09 (two checkpoints) | 07 D13, §8 items 5, 12; RQ H2 glosses; 04 §7.3 |
| B6 | C2 is computed on `lam_centred`; μ's own data side stays uncentred | the user, 2026-11-09 | 07 §8 item 9; ED §5 gloss |
| B7 | "Cheap-end tabular (≤ 0.5 A100-h)" is replaced by the pilot-timing rule | the user, 2026-11-09 | 07 §8 item 10; RQ §1 gloss |
| B8 | The pool stands as listed: MNIST out; `spokenarabicdigits`, `aloi` and `sc11` in; the anchor's μ with all three backbones | the user, 2026-11-09 | 07 §8 item 11; 03 §1b.6 |
| B9 | The grid may shrink from 8 to 7 datasets, only by the degradation rule; the two-threshold budget test; SC shrinks first; L2 | the user (2026-11-09; the test, the order and L2 on 2026-11-18). **The slot cost and its byte-order tie-break are an executor pin accepted by the controller**, not a user ruling | ledger Entries 2–3; 05 G3; RQ §1 glosses; 03 §6 amendment (§11) |
| B10 | The EMA schedule is a frozen recipe pin, not a μ input | the spec (07 D12, from the paper's Mechanism 3 and upstream's code); **no user ruling**. RQ:96's "equivalent knobs on μ" carries an executor-reading gloss (A57) awaiting the user's confirmation at G1 (07 Flag 19a; §16.4 item 1; §17) | 07 D12 |
| B11 | The G1-checklist decisions: the TAB ID rule confirmed; H2's absolute 12 after a drop confirmed; a domain made one-sided by gate 3 **excluded** and reported untestable after G3 (replacing the pin "score as filed"); the TS span reading confirmed; the AudioMNIST MIT licence confirmed | the user, 2026-11-18 | §16.1; gate-ledger Entry 5; 04 §7.3; 99 §6.5 line 25 |
| B12 | The one-sided exclusion's trigger is outcome-blind: the filed predictions over the post-G3 grid cells, not the resolvable cells | **the controller**, 2026-11-18, interpreting B11's exclusion | 04 §7.3; RQ H2 glosses; 99 §6.5 line 28; §5 H2 rule 4 |
| B13 | H2 needs at least 2 scored domains; fewer is *underpowered* | the user, 2026-11-18 | RQ H2 gloss "three records"; 04 §7.3; 99 §6.5 line 30 |
| B14 | The closure answers Q1–Q8, each option 1 (§16.2). Given after P0's outputs had been written but before any had been shown to the user or read by the controller (part C, C1) | the user, 2026-11-18T14:57:05Z (Q1–Q4) and 14:58:35Z (Q5–Q8) | closure register §1; RQ, ED, DM and constraints glosses; 02, 04, 05, 06 |
| B15 | A57 and A58: the RQ:96 and RQ:101 background sentences are glossed as executor readings, for user confirmation at G1 | **executor readings** accepted by the controller | RQ glosses; 07 §8 item 19; §16.4 items 1–2 |

### C. Changes after P0's first contact with real data (plan Task 14 Step 4)

From the first real-data μ run on, any change to the frozen set is logged here with its
reason, and superseded outputs move to `prereg/superseded/<n>/`, never deleted.

**Changes to the frozen set after P0: none.** P0's real-data run started at
2026-11-18T14:25:58Z at `81a9bec`. On the freeze candidate (§0, "Placeholders"; HEAD
`f21e44b`), `git log --format='%h %cI %s' 81a9bec..HEAD --` over the 21 files of §3,
`data/manifests` and `uv.lock` (no `--follow`, which accepts one path only) is empty, and so is
the `git diff` (§3). Nothing was moved to `prereg/superseded/`, which does not exist. The filed
outputs are those of the first real-data run: an earlier attempt, the same minute, aborted
before `predict` started (`/usr/bin/time` is absent on this system, exit 127; nothing was
written, `prereg/` unchanged; progress record), and no other μ run on real data preceded it.

**Rule changes made after P0's outputs were written**, outside the frozen set. None reads
benefit, because no benefit data existed at any point. But from 14:58:54Z on (the controller's
first read of the outputs; the user first saw μ values at 15:01:23Z), each was made by people
who had read the μ values, so each is disclosed here with its timing. Answer and reading times
are from the controlling session's transcript, checked by the controller and tabulated in
`docs/audits/g1/timeline.md`; commit times are git's; all times are laptop clock (§2).

| # | What | Who, when | What had been observed | Effect |
|---|---|---|---|---|
| C1 | The user's answers to Q1–Q8 (§16.2) | the user, 14:57:05Z and 14:58:35Z | `predict` had written P0's outputs at 14:42:01Z, and the full `verify` ran 14:42:04Z–14:57:56Z, so the answers fall during and just after `verify`. **No P0 output had been shown to the user or read by the controller before either answer**: Round 1 was put at 14:34:35Z, before any output existed, and Round 2 at 14:57:52Z; the P0 completion notice reached the controller at 14:58:45Z, and its first read of an output was at 14:58:54Z (`docs/audits/g1/timeline.md`). The closure register that drafted the questions was committed at 14:34:18Z, during `predict` and before any output existed. The user chose the recommended option every time | Scoring rules for H1–H5 and budget/gate rules (§5, §10, §12.2); no μ value |
| C2 | Freeze as filed and disclose; `frac_unstable_eq` an exploratory secondary (§16.3) | the user, 16:05:06Z, after reading the outputs | The near-saturation finding (§7, §13) | Adds one exploratory, threshold-free readout; nothing confirmatory changes |
| C3 | A full-data undefined Spearman in H1 or H4 is "undefined" and meets neither clause (`3a33508`, 16:09:31Z) | the controller, after reading P0's outputs | All 24 primary counts are distinct (§7), so for H1 the rule can bite only through a constant d | Moot for μ's side of H1 |
| C4 | R-a: the full-data undefined Spearman of a control drops the domain from that comparison for both μ and the control; a replicate with no defined domain is discarded and counted | the controller, after reading P0's outputs, reading the user's Q6 bundle (B21); for user confirmation at G1 | C4 is constant (1,024) in every audio primary cell, so the rule will fire for (audio, C4) | Decides how H5 compares μ with C4: on time series and tabular only (§8) |
| C5 | R-b…R-g, the `analysis_id` table, the `results/cells.csv` row order and the other batch-5 review r1 fixes (§16.4; `21e9460`–`664a3cf`, 16:31:00–16:32:10Z) | the controller and the executors, after reading P0's outputs | P0's μ values; no timing and no benefit | Budget projection, seeding and bookkeeping rules; no threshold, hypothesis or μ value |
| C6 | A38's and A55's 05 halves; the P1 shape-pass and Arm S plateau-pilot pins (`e078d6e`, 16:10:25Z; §16.4 item 17) | the controller and the executors, after reading P0's outputs | P0's μ values; no timing and no benefit | P1 budget pins; no threshold, hypothesis or μ byte |
| C7 | Docs batch 5 fix round 2 (`1cca497`, `90fa751`, `b2bffda`, 18:00:41–18:01:17Z; 99 §6.5 line 35): 03's fallback sentence now says the switch is the user's ruling (Q8; §11); R-a relabelled a controller ruling, R-b's unit "per run", R-f's P1 spend counted once, inside test (i); the `analysis_id` table's id 9 and replicate-outermost order (§10.6); stale wording marked superseded; the RQ gloss "correction to two glosses above" and the ED gloss "correction and three readings" (§5, §16.4) | the controller and the executors, after reading P0's outputs | P0's μ values; no benefit | Wording brought into line with the user's Q7 and Q8 decisions, labels corrected, and the bootstrap draw order fixed before any data exists to draw from; no threshold, hypothesis or μ value |
| C8 | The final whole-branch review (`0fba623`, 18:19:46Z; 99 §6.5 line 36): 06 gains the Phase-2 preflight version check, `uv run --frozen` for every μ or `verify` call, no import of `predict` by Phase-2 code, and `env -i` plus the pinned variables (§14) | the controller, after reading P0's outputs | P0's μ values; the review found no Critical issue and nothing that changes a filed number | Phase-2 requirements only; P0 unaffected (it ran under `uv run --frozen`) |
| C9 | `param_report` refuses to overwrite an existing `--out` unless given `--force`, and resolves its default path from the repository root (`f21e44b`, 18:25:45Z) | the controller, after the final review | — | Not in the frozen set; its output bytes are unchanged (§9, §2 step 5) |
| C10 | 06 §7.3's preflight check 2, which compares the manifest's hash with the tag message (§19), and the ED gloss correcting A62a's sweep range (§16.4, §17) (`4ea7d58`; 99 §6.5 line 37) | the controller, after prereg review r2 and this document's round 3 | P0's μ values; no benefit | Closes the delete-and-delist blind spot for automated launches; corrects an estimate's wording; no threshold, hypothesis or μ value |

**Every other commit after P0 was filed** (`19459bd`, 15:00:53Z) also postdates the reading of
μ values, and belongs to one of the rows above or changes no rule: `c800882` (16:06:52Z, the
clean-room scripts archived verbatim as evidence), `99035d3` (16:07:33Z, 07 D9's record of the
P0 observation, C2), `a762002`, `a4faa7c` and `2d565ab` (16:07:52–16:09:06Z, the user's Q1–Q8
answers and the exploratory readout written into the specs, C1 and C2), `2e7a8c7` (17:59:46Z,
this document's fix round 2), `0713a78` (the G1 audit records: timeline, arXiv feed, full
`verify` log), `ea1c74f` (this document's fix round 3) and the freeze commit's own edits of
this document.

*Why this is not a forking path.* A forking path needs an outcome to fork on. Every change
above was made with μ visible and benefit nonexistent, and none moves a threshold, a filed
prediction or θ\*. The one change that μ's values motivated (C2) adds a readout that is
labelled exploratory and can never decide a hypothesis. C4 was written knowing which domain
it would affect; its alternative (drop the domain for C4 only, keep it for μ) would compare
μ on three domains with C4 on two, which is not a paired comparison.

---

## 16. Decisions made before the freeze, and what the user still has to confirm

Four groups, by who decided and when. 16.1–16.3 are **user decisions**, each recorded by
AskUserQuestion with its UTC time in the controller's progress record (a working file outside
git) and, for 16.1, in gate-ledger Entry 5; the one without a recorded time is said so. 16.4
lists every rule that is **not** a user decision yet but is marked in a binding file or a spec
"for user confirmation at G1", plus the other items the G1 checklist must show the user, and
the records Entry 6 must carry. *Why list them here:* these readings are frozen **before** the
user has reviewed them (16.4 says why and what follows). A reading that is not listed would be
frozen without the user ever being asked about it, and a rejection could not then be filed
against it.

### 16.1 The user's G1-checklist decisions (gate-ledger Entry 5)

Each item below was an executor pin or reading, not a user ruling, until the user decided it at
the G1 checklist on **2026-11-18**, before the freeze and before the P0 run whose outputs are
filed. The decisions are recorded in gate-ledger Entry 5. Items 1–4 are ledger Entry 4's
G1-checklist confirmations (99 §6.4 line 47). Item 5 was added to the checklist by this
document's drafter, from 03 Flag 35's "the licence goes into the pre-registration"; it is not on
Entry 4's list. A sixth decision of the same checklist, **H2 needs at least 2 scored domains**,
was made by the user after Entry 5 was written; it is recorded in the RQ gloss "three records
on H2's Falsification bullet" (copied in §5) and in 99 §6.5 line 30, and Entry 6 records it in
the ledger.

1. **The TAB ID rule** (05 G3; 03 §1b.2; ledger Entry 4 item 1). The tabular primaries stand.
   A primary that is infeasible even at L2-C is replaced by the next feasible alternate
   (`higgs`, then `aloi`), each with its own timing run. If none remains, the primary is
   dropped as L1's drop. If fewer than two feasible tabular rows remain, the trigger fires.

   **Decision: confirmed** (the user, 2026-11-18; gate-ledger Entry 5). §12.2 states the rule.
2. **H2's absolute 12 after a tabular drop** (RQ H2 glosses; Entry 4 item 2). After a drop the
   clause reads "< 12 of 21 cells sign-resolvable → underpowered". The alternative was to
   rescale the 12.

   **Decision: confirmed, the absolute 12 is kept** (the user, 2026-11-18; gate-ledger Entry
   5). The executor's derivation from ED §1's "never … thresholds" is now a user ruling.
3. **Scoring a domain whose prediction a gate-3 choice made one-sided** (04 §7.3; Entry 4 item
   3). The two options were (a) the then-current pin, **score as filed**: balanced accuracy 0.5
   and the CI {0.5}, so the domain cannot pass and counts toward falsification; or (b) the
   round-2 re-review's recommendation, **exclusion** (99 §6.4 line 47).

   **Decision: (b), exclude** (the user, 2026-11-18; gate-ledger Entry 5; 04 §7.3; 99 §6.5
   line 25). Such a domain is not scored and is reported as *untestable after G3*, like the edge
   rule. This replaces "score as filed". θ\* is not recomputed, and gate 3 records the case
   before any grid run (§6.1, §10.6).

   *How the trigger was later narrowed.* Entry 5 and the RQ gloss of the same day worded the
   trigger as "a domain whose resolvable cells are all predicted the same class", which reads
   outcomes. A controller ruling the same day made it outcome-blind: the domain's filed
   predictions over its post-G3 grid cells (04 §7.3; the RQ glosses copied in §5; 99 §6.5
   line 28). The ledger is append-only, so Entry 5 is not edited; Entry 6 carries a
   "Correction of Entry 5" (§16.4 item 19).
4. **The time-series span length** (01 §3.2; ED §2 gloss; Entry 4 item 4). "Mean span 4" read
   as p = 1/4, truncated to [1, 8] by conditioning, realized mean ≈ 3.11. The alternative was to
   change p or the truncation, which would have changed every time-series row's mask and μ.

   **Decision: confirmed** (the user, 2026-11-18; gate-ledger Entry 5). The masks P0 files are
   those of this reading (§4.3).
5. **The AudioMNIST licence** (03 §2.2, Flag 35; §12.1). Recorded as MIT (© 2018 soerenab), so
   the licence swap rule does not trigger. The alternative was to rule it restrictive, which
   would first have required settling §12.1's tension between 03 Flag 6 and 03 §1b.2.

   **Decision: confirmed, MIT** (the user, 2026-11-18; gate-ledger Entry 5). The swap rule does
   not trigger.

### 16.2 The user's answers to the pre-freeze closure questions (Q1–Q8)

The closure register (`docs/superpowers/phase2-prep/closure-register.md` §1) put eight
questions to the user in two rounds; the user chose the recommended option 1 every time (Q1–Q4
at 2026-11-18T14:57:05Z, Q5–Q8 at 14:58:35Z, by the session transcript; §15 part C says where these fall relative to P0).
Each answer is a marked "user decision" gloss in a binding file, copied in this document, and
each spec carries it.

| Q | What it settles | Where it is copied or applied here |
|---|---|---|
| Q1 | H2: "scored" = not excluded and ≥ 6 resolvable; the verdict order underpowered → falsified → pass → not supported; an incomplete cell is not resolvable and stays in the denominator (B02–B05) | §5 H2 (gloss and list), §10.4, §10.7 failed runs |
| Q2 | "CI includes v" = "lower bound ≤ v", for H1 and H2; H1 gets a third verdict, *not supported* (B08) | §5 H1 (gloss and list), H2 |
| Q3 | Sign-resolvability by the hybrid interval Δ̂ ± t₀.₉₇₅,df·SE, strict (B10; A59's cost) | §5 H2 (gloss), §10.4 |
| Q4 | The sweep picks Arm P by validation linear-probe top-1 at truncation, Arm S by its head's val top-1; the online encoder everywhere (B12) | §10.1, §10.7 (ED gloss) |
| Q5 | H3's EMS estimator and H3b's descending match; H4's L1/L2 failure rules, mediation and "anchor OK" (B13–B18) | §5 H3, H4 (gloss and lists) |
| Q6 | H5: Δρ = ρ_μ − \|ρ_c\|, the one-sided 90% bound, the verdicts, the paired drop for an undefined Spearman (B19–B21) | §5 H5 (gloss), §8 |
| Q7 | Budget: the tabular time-cap with its 50-epoch floor; P1's full-protocol pass and Arm S pilots; Arm P projected at its cap; test (ii) counts every GPU-h; validation as written (C01–C05) | §10.7, §11, §12.2 (ED gloss) |
| Q8 | Gates: G2's pass statistic and its escalation; the late trigger (finish if ≤ 300 h, disclose); every fallback switch is the user's; `pair: null` → the user; scoop hits ruled by the user (C06–C11) | §6.2, §12.2 (DM and constraints glosses) |

### 16.3 The user's decision on the P0 finding

At 2026-11-18T16:05:06Z, after P0's outputs had been read and the near-saturation finding (§7,
§13) put to the user, the user chose **"Freeze as filed + disclose"**: every hypothesis and
statistic stays exactly as pre-registered, the observation is recorded in this document (§7,
§13, §18), and `frac_unstable_eq` is an **exploratory secondary** with no confirmatory status
(§10.6; 04 §7.5; 07 D9). The GPU plan is unchanged. The alternatives put to the user, not
chosen, were to change the primary statistic before the freeze, as a logged deviation made
without any outcome, or to take the fallback question (the progress record's "substantive
finding" entry).

**The private remote.** At 2026-11-18T17:59:24Z (the session transcript's time of the answer;
the question was put at 16:32:42Z) the user chose
the repository name **`jepa-mu-prereg`**, as **private**: `github.com/ObvMamut/jepa-mu-prereg`,
to which the branch `phase1-p0` and the tag `prereg-v1` are pushed at the freeze (§2 step 5).
The controller ruled that the push goes ahead, since the user chose the name and the approved
plan authorized the single private push (plan Task 15 Step 6). The progress record's
17:59:46Z, equal to `2e7a8c7`'s commit time to the second, is when the controller wrote the
record, in the same shell command as that commit (`git log`; the answer time is from
`docs/audits/g1/timeline.md`).

### 16.4 G1 confirmations pending

**How these items are frozen** (controller rulings, 2026-11-18, progress record; they replace
the earlier ruling that a rejection would be "one-line edit before the tag"). At 17:59:38Z (session
transcript; the progress record wrote it at 18:00:13Z) the user stepped away and asked the project to continue fully autonomously, with no further
questions. The controller then ruled to freeze **without** waiting for the user's confirmation
of the items below. So:

- every item below is **frozen as written**, labelled as it is where it is written (executor
  reading, executor pin or controller ruling), and **pending the user's confirmation**. None is
  a user decision;
- the user reviews them **after the tag and before any GPU run**;
- a rejection is filed as a dated entry in `prereg/amendment-0-g1-confirmations.md`, tag
  `prereg-v1.0.1`, before any GPU run and with the user's written approval (A07, item 9; §2
  says why the series is numbered 0, not 1);
- gate-ledger Entry 6 records that **the user had not reviewed these items at the tag**.

*Why this keeps the pre-registration's integrity.* Before any GPU run no benefit data exists,
so a rejection can be informed by P0's μ values and by nothing else, and the amendment's "what
had already been observed" says exactly that: "P0's μ values; no benefit". Every item below was
already written, and visible in the repository, before the tag.

*Executor readings glossed on binding files* (each gloss says "for user confirmation at G1"):

1. **A57, RQ:96** ("equivalent knobs on μ"): read as knobs on the dynamics μ governs; only
   mask ratio and predictor scale move the init-time count. Copied below.
2. **A58, RQ:101** ("confirmed … plus CIFAR/STL/ImageNet I-JEPA"): the init-time boundary is
   confirmed on tabular data only; for images it is null (K.2). Copied below.
3. **A60, A61, A62(a)** (ED gloss "three clarifications of budget and operations text"): the
   checkpoint cadence, row 13's fit count and GPU-h, reserve item (a)'s sweep cost.
4. **A21** (ED gloss on "Fallback at any OOM: b128"): a micro-batch of 128 inside the binding
   batch of 256 (§10.7).
5. **A63** (DM gloss on "≥ 60 h true reserve"): superseded by 240 h minus the all-in
   projection, ≈ 38 h at the central estimate (§12.2).
6. **R-b and A43** (ED gloss "two notes", review r1, with its correction, ED gloss
   "correction and three readings"): the time-cap divides by the projected epoch time, so row
   10 projects to ≈ 1.6 h per run (§12.2); the retrieval audit runs on the primary checkpoint
   and reports MRR against a permutation null (§10.3). The correction gloss's items 2 and 3
   are readings of the same kind: ED's "63 h reserve" is 240 h − the all-in projection
   (≈ 38 h, an estimate), and ED's "switch to the fallback" is the user's ruling (closure Q8).
7. **The RQ:294 gloss** ("gate-1 checkpoint, 2026-11-18, executor reading — for user
   confirmation at G1", a correction of the H2 scope gloss) still carries its "for user
   confirmation" marker. It is **moot**: its substance, keeping the absolute 12 after a drop,
   became a user decision at the G1 checklist (16.1 item 2). Nothing is pending there.

*Executor readings and pins in the specs, not glossed on a binding file:*

8. **A06** (05 §5.6): the ladder's former item 4, "switch SC to the pre-listed subsample
   variant", is removed, and items 2–3 are re-costed (§12.2).
9. **A04, A07, A12** (05 §5.3, §4.4, G3): the 25 h sweep comparison is made once, for L0-A;
   every amendment needs the user's written approval; the VRAM envelope is measured peak
   allocated memory ≤ 3.3 GiB, and a failed timing run is handled by cause (§10.7, §12.2).
10. **R-c, R-e, R-f, R-g** (05 P1, §4.4, G3): a censored Arm S pilot is projected at 100% of
    cap_S, and tabular Arm S pilots use the time-cap computed first; a refused amendment 1
    applies the next combination; P1's spend is counted once, inside test (i), and test (ii)
    adds only the sweeps and the continuations; a swapped-in tabular alternate gets a 3-family
    timing pass (§12.2).
11. **04's executor readings and this document's** (04 §7.2, §7.5, §7; §5): that H1's pass and
    falsification clauses cannot both hold; how the Q6 replicate rule carries to H4's
    per-domain CIs; the statistic and CI of the `frac_unstable_eq` readout; the `analysis_id`
    table, with its 9 ids and the replicate-outermost order (§10.6); and two corners this
    document pins in fix round 3, H1's full-data pooled point with one undefined domain and an
    H5 control with no defined domain (§5), and the tag of a second amendment-0 entry,
    `prereg-v1.0.2` (§2).
12. **The L1 slot-cost rule** (05 G3): drop the tabular slot with the highest slot cost, ties
    by byte order. An executor pin accepted by the controller, never put to the user (§12.2;
    §15 B9).
13. **The other class A pins of the closure register** (A01–A66, less those listed above):
    "the executor writes the value; the user sees it at the G1 checklist" (register, "How to
    read this"). The checklist shows them by owner document (register §3). One of them sits
    close to an interpretation and deserves the user's attention: A15, the plateau rule's
    exact semantics, including its warmup clause "e ≥ W_ep + patience" (§10.7), because
    "every clause changes the stop epoch, and so changes cap_S and Δ" (register A15).

*Controller rulings that the user has not ruled on:*

14. The **outcome-blind one-sided trigger** (§5 H2 rule 4; 04 §7.3), which narrowed the user's
    G1 decision to exclude; and **R-a** (the RQ gloss headed "executor reading of the Q6 bundle
    (B21)", relabelled a **controller ruling (reading of the user's Q6 bundle B21) — for user
    confirmation at G1** by the RQ gloss "correction to two glosses above"; both copied under
    H5 in §5): a full-data
    undefined Spearman drops the domain for both μ and that control; a replicate with no
    defined domain is discarded and counted (§5 H5, §8). It fires: C4 is constant in audio.
15. The **full-data undefined Spearman for H1 and H4** → "undefined", meeting neither clause
    (§5; 04 §7.5). Made after P0's outputs were read (§15 part C).
16. **R-d** (the validation draws, d = the draw index 0…7; §10.7), restoring the closure audit's
    pin; and the **`results/cells.csv` row order** (sorted by `cell_id`, positions fixed over
    the full 26-row list; §10.7; 05 §2).
17. The **P1 shape-pass and Arm S plateau-pilot pins** (05 P1: 40 short timed runs ≈ 1.8 GPU-h
    and 8 plateau runs ≈ 2.2 GPU-h, estimates; §11), written from the register's budget-script
    assumptions; and **A14**'s ≥ 40-min late-window clause (§12.2).
18. **A66 not applied as an edit**: the ledger header's two stale section references are
    corrected in Entry 6, because the ledger is append-only (§2).

*Records Entry 6 must carry* (the ledger is the repository's audit trail, and these facts now
live only in the controller's working file):

19. The **Correction of Entry 5** (the trigger wording, 16.1 item 3) and the user's minimum of
    2 scored domains, which Entry 5 predates. That decision has **no recorded time**: it comes
    before P0 by the order of the progress record (its line precedes P0's), and Entry 6 should
    say exactly that.
20. The **UTC times of the decisions** in 16.2 and 16.3 and of the remote's name, the times of
    P0 (§18), and the laptop clock's offset from GitHub's (§2).
21. The **fresh-clone results** at `82821dc`, `a2216a5` and `81a9bec` (§2), and the one at the
    freeze commit.
22. **That the user had not reviewed the items above at the tag**, and the amendment-0
    procedure for a rejection (this section's lead; §2).
23. The **raw JSON** of the remote's CreateEvent for the tag and of
    `git/refs/tags/prereg-v1`, verbatim (§2).

The binding-file glosses of items 1–6, verbatim, in that order (R-a's two glosses are copied
under H5 in §5):

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on item 3 of the
> source theory's "equivalent knobs" list ("EMA rate, mask ratio, and predictor scale are
> equivalent knobs on μ", the paragraph at RQ:96). "Equivalent knobs on μ" is the source
> paper's abstract phrasing. Read it as *knobs on the dynamics μ governs*. Only mask ratio
> and predictor scale move the init-time unstable-mode count this study files. The EMA rate
> changes how fast a mode escapes or collapses, not whether it does
> (`docs/architecture/07-mu-estimator.md` D12; the source's Mechanism 3). No hypothesis,
> threshold or prediction changes. Record: closure register A57 (07 Flag 19a, K2).

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on the sentence
> "Its validation is strictly in-regime: … configs plus CIFAR/STL/ImageNet I-JEPA" (RQ:101).
> The quantitative init-time boundary is confirmed on tabular data only. For images the
> source states that the init-time quantity is null (its Appendix K.2), and its
> CIFAR/STL/ImageNet evidence is equilibrium-time. This study's "published boundary" is the
> tabular boundary plus the 07 D13 smoke pair (07 §8 item 7). No hypothesis changes.
> Record: closure register A58 (07 Flag 19b, K2). Both glosses restate 07's own adjudicated
> background wording, which is why they are class A and not B.

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** three
> clarifications of budget and operations text, none of which changes a design choice.
> 1. *Line 204, "checkpoint/resume every 10 min".* Read as "at the first epoch boundary at
>    least 10 min after the previous checkpoint", per `docs/architecture/99-redteam-report.md`
>    §2.3 row 19 (06 §6.3, 02 §8).
> 2. *Row 13 (line 332), "~250 fits … 5.0".* The row is 2,664 linear fits plus 216
>    attentive fits (04 §2–§3). Its GPU-h is ≈ 2.6–4.6: extraction ≈ 1 h, attentive
>    1.5–3.5 h, retrieval ≈ 0.05 h, and linear/kNN on CPU, 0 GPU-h. This is an estimate,
>    and G3 projects it.
> 3. *Reserve item (a) (line 376), "≈ 15–20 GPU-h".* The LR sweeps cost ≈ 29–48 GPU-h at
>    planning rates by 02 §4.2's formula, and the 25 h rule makes the sweep 2-point
>    (≈ 29–32 h). Item (b)'s continuation cost waits for the user's budget answer (Q7).
> Record: closure register A60, A61 and A62(a).

> **Gloss (pre-freeze closure, 2026-11-18, correction to the A62a gloss above):** the A62a gloss above
> says the LR sweeps cost "≈ 29–48 GPU-h at planning rates". Its lower end is the 2-point
> figure and its upper end is the 3-point one, so the range mixes two grids. The figures are:
> the 3-point sweep is ≈ 43–48 GPU-h at planning rates (Arm S using 80% to 100% of cap_S) by
> `02-training.md` §4.2's own formula, which is above `05-experiments.md` §5.3's 25 h rule,
> so that rule selects the **2-point** grid, at ≈ 29–32 GPU-h at L0-A (≈ 26.7 h at the L0-B
> choice). The sweep enters test (ii) only. All of these are estimates, from the closure
> register §4 and 05's current sweep text, and gate 3 replaces them with measured values.
> The gloss above is left as written.

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on
> "Fallback at any OOM: b128" (line 214). Read as a *micro*-batch of 128 inside the binding
> effective batch of 256 (gradient accumulation; `docs/architecture/02-training.md` §1.2),
> with LR and schedule unchanged. A literal batch of 128 would change the binding batch and
> the anchor's filed 256-sample mask draw. Record: closure register A21.

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on §4.3's
> "≥ 60 h true reserve" (line 339). This is superseded by the 2026-11-18 budget test
> (`research-question.md` §1 gloss, lines 55–69). After G3, the reserve is 240 h minus the
> all-in projection. At the closure register's central estimate that is ≈ 38 h, and ≈ 98 h
> to the 300 h budget. Both figures are estimates. Record: closure register A63.

> **Gloss (pre-freeze closure, 2026-11-18, executor reading — for user confirmation at G1):** two notes.
> 1. *Row 10 and the thermal discount.* The tabular time-cap (the gloss on row 10 above)
>    divides 1.6 GPU-h by the **projected** epoch time G3 uses, measured ÷ D, so row 10
>    projects to ≈ 1.6 h × slots at any D (controller ruling R-b).
> 2. *Lines 273 and 527 (the retrieval audit).* "Final-checkpoint" and "run on every final
>    checkpoint" are read as the **primary (plateau) checkpoint**, and "bits vs chance" as
>    MRR against a permutation null (`04-evaluation.md` §3.4). Record: closure register A43.

> **Gloss (pre-freeze closure, 2026-11-18, correction and three readings, for user confirmation at G1):**
> 1. *The row-10 note's unit.* The note above says row 10 projects to "≈ 1.6 h × slots".
>    The unit is "≈ 1.6 h **per run** (× the slot's runs)". Its words "controller ruling
>    R-b" mean the **executor reading** R-b, as the header of that gloss says.
> 2. *"63 h reserve" (lines 369, 375, 604).* Read as: the reserve is 240 h − the all-in
>    projection (≈ 38 h at the central estimate, closure register §4; an estimate).
> 3. *"Switch to the fallback" (line 594).* The triggers fire automatically, but the switch
>    is the user's ruling (decision-memo §5 gloss; closure Q8).

---

## 17. Other open items carried to the freeze

None of these changes a filed value.

- **07 Flags 19a and 19b** (RQ:96, RQ:101). Since 2026-11-18 each sentence carries an executor
  reading gloss (A57, A58; §16.4 items 1–2; 07 §8 item 19). They close only when the user
  confirms the glosses at G1. Until then the paper must not quote either sentence as the
  study's own claim. (Fix round 1 of this document cited them as RQ:57 and RQ:62, line numbers
  that moved when RQ grew; closure register A55.)
- **The LR-sweep estimate.** Fix round 1 carried "15–20 h", a harmonized guess. By 02 §4.2's
  own formula the 3-point sweep is ≈ 43–48 GPU-h at planning rates (Arm S using 80% to 100% of
  cap_S), so the 25 h rule selects the 2-point grid, at ≈ 29–32 GPU-h (≈ 26.7 h at L0-B)
  (closure register A03; 02 §4.2; 05 §5.3). The ED gloss copied in §16.4 says "≈ 29–48 GPU-h"
  for the sweeps; its lower end is the 2-point figure, and the gloss is left as written. A
  correcting ED gloss (`4ea7d58`), copied directly after it in §16.4, gives these figures. These
  are estimates; gate 3 replaces them with measured values. The sweep enters test (ii) only.
- **P0's CPU time, measured.** 07 Flag 21 estimated about 2.5 h single-threaded,
  pessimistically. The real run took **16 min 3.51 s** for `predict` and **15 min 51.58 s**
  for the full `verify` re-run, both single-threaded (§18). 0 GPU-h.
- **Stale wording in the specs**, none of which changes a rule, all superseded by the text
  here and by the review fixes where they were found. Listed so that a reader who meets them
  knows which wins. Re-checked against `docs/` on the freeze candidate (§0, "Placeholders";
  `docs/` is not certified, and the freeze commit does not change it), after the docs batch 5
  fix round 2, the final review and the pre-freeze follow-ups (`1cca497`–`4ea7d58`):
  - 02 §6.3's mediator table now heads its retrieval row "Retrieval audit (MRR vs permutation
    null)", as A43 reads it, and still says "final primary checkpoint only": that is the
    primary (plateau) checkpoint of each run (§10.3).
  - 05 P1 (b)'s "mask-ratio knob" wording is annotated by a later ruling bullet in the same
    item; the init-gain pair of §6.2 is what G2 uses.
  - Flags of 02 and 05 written before the closure keep the older "63 h reserve" and
    "~15–20 h" sweep wording as history (02 Flag 2; 05 G3's fix-round-1 correction and its
    pre-closure budget restatement; 05 §9 Flag 1); the body text and the later flag bullets
    are current (§12.2). ED's own "63 h reserve" sentences carry the gloss copied in
    §16.4.

  Two items of fix round 2's list are fixed in the specs and dropped: 02's retrieval-row
  header (renamed) and 06 Flag 3, now marked "Superseded 2026-11-18 (closure A13)" in place.
- **The arXiv version of 2610.02344** (plan Task 15 Step 4), from the arXiv Atom API
  (`http://export.arxiv.org/api/query?id_list=2610.02344`); gate-ledger Entry 6 records it too:

  v1 is the latest version: published 2026-10-01T18:16:38Z and updated 2026-10-01T18:16:38Z (arXiv's clock; no revision); queried 2026-11-18T18:30:38Z (laptop clock); the feed is archived as `docs/audits/g1/arxiv-2610.02344-atom.xml` (`0713a78`).

---

## 18. What had been observed at freeze time

The anti-fooling clause: a reader must know what we could see when we committed to these
predictions.

**Seen before the freeze.**

- Public metadata of every pool dataset: counts, lengths, channel numbers, feature types and
  licences (03 §1b, §2).
- The raw data of all 20 dataset rows and the processed train, validation and test arrays built
  from them, each hash-pinned in `data/manifests/` (03 §8). The loaders assert the published
  counts. The manifests record these retrieval dates (`retrieval_date`):
  - **2026-11-09**: `cifar100`, `elecdev`, `pendigits`, `sc11`, `sc35`, `sc35b`, `sc35c`,
    `spokenarabicdigits`, `twopatterns` (9 rows);
  - **2026-11-18**: `adult`, `aloi`, `audiomnist`, `crop`, `forda`, `helena`, `higgs`,
    `jannis`, `melbournepedestrian`, `starlightcurves`, `wafer` (11 rows).

  The 20 manifests were committed in `01973e7` (2026-11-18) after `registry fetch --all`,
  `verify --all` and `rebuild --check --all` all reported 20 of 20 ok, so the processed bytes
  were rebuilt from `raw/` and reproduced exactly (03 §8.2 check 5).
- **Three clean-room checks** (`docs/audits/cleanroom-*.md`; scripts archived verbatim in
  `docs/audits/scripts/`), each by an agent that wrote its own implementation from the specs
  before reading production:
  - *The estimator*, from 07 alone: matched production on all 49,469 cell values of the 30
    synthetic fixture cells at `%.12g`, 0 mismatches, no production defect; re-run on the
    extended fixture at `a2216a5`, 75,176 values, 0 mismatches. The 07 wording it showed to be
    open is clarified in 07 Flag 38 (F1–F14; 99 §6.5 line 27), which changes no code. It used
    synthetic fixtures only.
  - *The tokenizers*: byte-identical to production on all 37 pool slugs plus 8 synthetic
    tabular manifests (geometry, index map, tokens, flattening). To do so it **opened real
    train arrays read-only** (`mmap_mode='r'`), and computed no μ, spectrum or control (99
    §6.5 line 29).
  - *The masks*: all 37 mask rows match; 32 are bit-exact with the spec-natural numpy call,
    and the 5 tabular rows are bit-exact once the oracle uses production's documented
    `rng.permutation(F)[:k]` instead of `rng.choice(F, k, replace=False)`. 321 distributional
    tests and 459 exact invariant checks found no defect. It used no data (99 §6.5 line 31).

  **What this shows, in two tiers.** The estimator, the tokenizers and the mask
  *distributions* can be re-implemented from the specs. The pinned *values* (the mask moments,
  `mask_moments_sha256`, p_tgt 0.42589 for the anchor and 0.425552 at context ratio 0.4) depend
  on the exact random stream, which the specs describe as distributions, so reproducing them
  needs the hashed `masks.py` under the `uv.lock` numpy (cleanroom-masks §6).
- A hardware benchmark of the GPU on synthetic random tensors (`tools/bench_gpu.py`,
  2026-11-08; `research/constraints.md`). It used no study data.
- **At the freeze, also the μ pipeline's outputs on real data** for all 77 cells, from train
  splits only (§4.4): the unstable-mode counts, their secondaries, the controls C1–C5, θ\* and
  the init-gain classification, with the smoke pair or its escalation (§6.2, §7).

  Confirmed against the filed run: P0 ran on 2026-11-18 and filed all 77 cells (the CSV has
  77 rows, `prereg/mu-v1/cells/` has 77 files); `smoke_pair.json` names a pair, `-mulo` =
  `cifar100pis0020` and `-muhi` = `cifar100pis0010`, with `escalation` null (§6.2).

**Not seen before the freeze.**

- **No training run** of any arm on any study dataset, on any device.
- **No benefit data**: no probe fit, no accuracy, no Δ or d, no CI, no sign.
- No mediator trajectory, no retrieval audit, no pilot timing.
- **GPU-hours spent on the study: 0** of the 300 GPU-h budget.

**The P0 run** (`docs/audits/p0/p0-run-2026-11-18.log` and the logs beside it; committed in
`19459bd`, "p0: mu predictions for full candidate pool (pre-freeze)"):

| Step | Start (UTC) | End (UTC) | Wall clock | Max RSS | Exit |
|---|---|---|---|---|---|
| P0 at HEAD `81a9becbc2c18c3df71e8b067c4d5ca18cee1b15`; frozen set clean (21 files) | 2026-11-18T14:25:58Z | | | | |
| `predict --data-root data --out prereg/mu-v1` | 14:25:58Z | 14:42:01Z | 16 min 3.51 s | 2,510,652 KB | 0 |
| `param_report --out prereg/recipes-v1.csv` | 14:42:01Z | 14:42:04Z | 3 s | | 0 |
| `verify` (full: hash check of the outputs, then a bitwise re-run) | 14:42:04Z | 14:57:56Z | 15 min 51.58 s | 2,496,868 KB | 0 |

`verify` printed one note, as expected before the freeze: "MANIFEST-v1.sha256 does not exist
(pre-freeze); code hashes not checked". With the manifest present, the full `verify`
(checks 1–3, including the code hashes) was run again on the freeze candidate,
2026-11-18T18:30:35Z–18:48:21Z (laptop clock): exit 0, 17 min 46 s wall (slower because the
test suite ran on the same CPU), maximum RSS 2,489,276 KB, nothing printed
(`docs/audits/g1/verify-full.log`, `0713a78`; §19).

All three steps ran under `uv run --frozen` from `docs/audits/p0/p0_run.sh`, in a harness shell where
`OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`, `OMP_*` and `MKL_*` were unset when checked
afterwards (§14; P0's log does not record environment variables). The
`param_report` step would now refuse to run as written, because `prereg/recipes-v1.csv` exists
and `f21e44b` made the script refuse an existing `--out` without `--force`; its output bytes are
unchanged, and a re-run writes to a scratch `--out` and is compared with `cmp` (§9).

**Sanity checks on the filed outputs: the D7 exclusions** (re-derived for fix round 3 from
the cell files, and the data side recomputed from the frozen code for all 37 pool rows, whose
`n_valid_data` and `n_excluded_data` match the 77 filed cells exactly; the scratch script is not
part of the study). Fix round 2 of this document said "720 on every `cifar100*` row, 6 on
`adult` and none elsewhere". That was wrong, and so is the progress record's line that it
followed; the final whole-branch review found it (99 §6.5 line 36; progress record). The
correct counts:

| Rows | Data modes excluded | Valid | Why |
|---|---|---|---|
| every `cifar100`, `cifar100ctx*` and `cifar100pis*` row except `cifar100ctx70` | 720 | 2,352 of 3,072 | the anchor mask's 15 never-context tokens × 48 coordinates have zero rows in Σ₁₁ (07 D7) |
| `cifar100ctx70` | **768** | 2,304 | 16 never-context tokens × 48: token 54 is also never in context in that row's 1,024 pinned draws |
| `adult` | 6 | 82 of 88 | §4.3 |
| `spokenarabicdigits` | **296** | 900 of 1,196 | |
| `wafer` | **1** | 151 of 152 | the one near-floor exclusion, below |
| every other row | 0 | | |

The predictor side excludes 96 modes per draw on B1 (its W_p has rank 96 of 192) and none on B2
or B3. Only alternates and mask-ratio settings carry the corrected rows, so no primary cell and
no filed prediction changes; the correction is to this document's description of them.

**How close the D7 decisions sit to the floor** (from the same recomputation; the floor
excludes a_k ≤ 1e-12·a_max). Every excluded mode is far below the floor (at most
3.0e-17·a_max) except **`wafer`'s**: its excluded mode sits at **7.0e-13·a_max, 1.43× below the
floor**, and its next mode, kept, at 1.27e-11·a_max. One kept mode is close from the other side:
**`starlightcurves`'** smallest valid mode is at **1.24e-12·a_max, 1.24× above the floor**. Every
other row's smallest kept mode is ≥ 1.4e-09·a_max. So two decisions, both on time-series
alternates, would flip if the eigenvalues moved by a factor of about 1.2–1.4: on another BLAS
build or CPU, `wafer` could keep a 152nd mode, or `starlightcurves` lose its 1,024th. That is
inside 06 §6.1's scope statement, which claims bit-identity on this machine only (§14). Neither
row is a primary, and neither enters a confirmatory test unless a swap brings it in (§12.2).
(The final whole-branch review called `wafer`'s the only near-floor decision; it did not report
`starlightcurves`' kept mode, which this recomputation found.)

**Checks run on the freeze candidate** (§0, "Placeholders"; 2026-11-18, HEAD `f21e44b` with
round 3's edits in the working tree): `uv run --frozen pytest -q tests/mu/test_predict.py
-k "manifest_must_list or full_mode_requires or determinism_two_subprocesses or hash_only"` →
`12 passed, 97 deselected in 65.06s (0:01:05)`, which includes
`test_determinism_two_subprocesses`. `git log -1 --format='%h %cI %s' -- data/manifests` →
`01973e7 2026-11-18T13:42:37+01:00 data: manifests for all 20 slugs (fetch, verify --all and
rebuild --check all ok)`, that is 12:42:37Z, before P0.

**Compute.** P0 is CPU only: 0 GPU-h and 0 VRAM, about 32 min of single-threaded CPU in all,
against 07 Flag 21's pessimistic 2.5 h estimate. The grid this freeze makes possible is
estimated, at the closure register's central planning rates, at L0-B: ≈ 175.1 h training
matrix and ≈ 201.8 h all-in, against the 180 h and 240 h tests, the 240 h working cap and the
300 GPU-h budget of `research/constraints.md` (§12.2; 05 G3). These are estimates. Gate 3
replaces them with measured numbers before any grid run, and the GPU-hours spent on the study
so far are 0.

No other μ run on real data preceded the filed one (§15 part C).

---

## 19. The freeze manifest, inlined (05 §4.3 steps 1–2)

**What the manifest must list** (05 §4.2; controller ruling, Task 13 fix round 2; §15 A15).
`verify`'s manifest check (`--hash-only`, and the first step of the full check) re-hashes every
listed file, **and** reports as `UNLISTED` any file of the following set that the manifest
omits:

- every file of `frozen_paths()` (§3);
- every dataset manifest `data/manifests/*.json`;
- `uv.lock`;
- `prereg/predictions-v1.csv` and `prereg/recipes-v1.csv`;
- every file under `prereg/mu-v1/` (the cell files, `degeneracy_report.json`,
  `smoke_pair.json`, `OUTPUTS.sha256`).

So the manifest cannot silently lose an output, a dataset manifest or the lock file, and a new
in-repo import of μ's code fails the check until the manifest is regenerated, which after the
freeze is a logged deviation.

**How the check works** (`verify.py`'s docstring and `required_paths`). The set the manifest
must list is `required_paths()`: the union of `frozen_paths()`, the three named files (required
**whether or not they exist**, because an absent file cannot be listed either), and every
*existing* file matching `data/manifests/*.json` or lying under `prereg/mu-v1/`. On the freeze
candidate (§0, "Placeholders") that set has **124 paths**: 21 code files, 20 dataset manifests,
3 named files and 80 output files (77 cells, `degeneracy_report.json`, `smoke_pair.json`,
`OUTPUTS.sha256`). The controller built `prereg/MANIFEST-v1.sha256` with the command below: it
has 124 lines, it lists exactly `required_paths()`, and `verify --hash-only` exits 0 against it
(progress record, 2026-11-18; the line count and the exit status re-checked for this round).
Each problem is one line on stdout, and any line makes the exit status 1:

| Line | Meaning | Mode |
|---|---|---|
| `MISMATCH <path>` | a listed file's sha256 differs from the manifest | both |
| `MISSING <path>` | a listed file does not exist, or the manifest itself is missing | both; before the freeze, full mode skips check 1 with a note on stderr instead |
| `UNLISTED <path>` | a file of `required_paths()` (or of the output directory, check 2) is not listed | both |
| `RERUN-DIFFERS <path>` | the bitwise re-run produced different bytes | full only |

`--hash-only` runs check 1 alone. It imports only five of the files it certifies:
`jepa_mu/__init__.py`, `jepa_mu/mu/__init__.py`, `jepa_mu/mu/verify.py`,
`jepa_mu/utils/__init__.py` and `jepa_mu/utils/hashing.py` (`verify.py:91`; checked with
`python -X importtime`). So a post-freeze edit to any other certified file shows as `MISMATCH`,
while an edit that breaks one of those five can show as a traceback instead. Either way the
exit status is nonzero. It is the preflight of every Phase-2 run (06 §7.3).

**The blind spot, and how it is closed.** For the globs and the tree, only files that exist
are required. A dataset manifest or an output file that is **both deleted from the disk and
deleted from the manifest** therefore passes check 1: nothing on disk asks for it, and nothing
in the manifest lists it. The three named files and the code closure are not exposed, because
they are required by name or computed from the code. The manifest's own hash closes the gap:
`sha256(prereg/MANIFEST-v1.sha256)` is written into the `prereg-v1` tag message (§2 step 4),
and the manifest's full text is inlined below, in a commit the tag certifies. A manifest edited
to drop a line no longer has that hash. *Why not make the check itself stricter:* the set of
outputs is what P0 produced, so `verify` could only learn it from a list, and the manifest is
that list; certifying the list is the honest fix.

*Closed for whom.* An auditor closes it by comparing the manifest's hash with the tag message
and with the value printed below (§2, skeptic step 2). An automated Phase-2 launch closes it
too: 06 §7.3's preflight check 2 (`4ea7d58`, controller ruling, 2026-11-18) compares
sha256(`prereg/MANIFEST-v1.sha256`) with the value recorded in the `prereg-v1` tag message (the
newest amendment tag's, after an amendment) and refuses to start on a mismatch. A manifest and
an output both deleted after the freeze therefore fail that preflight.

**Where it landed, and what was tested.** The completeness check landed in `a2216a5`
("verify requires outputs listed", Task 13 fix round 2), and the missing-manifest line in
`81a9bec` (fix round 3), both before P0 and both inside the frozen set. Run on the freeze
candidate (2026-11-18), `test_manifest_must_list_what_the_freeze_certifies` (seven cases: a
dataset manifest, `uv.lock` listed-but-dropped and absent, each prereg CSV, a cell file and
`OUTPUTS.sha256`, each dropped from a scratch copy's manifest and each reported as exactly one
`UNLISTED` line under `--hash-only`) and `test_full_mode_requires_the_certified_files_too`
(the same rule in full mode) passed, within the `12 passed, 97 deselected` run of §18.

**A practical note for the builder.** The command below lists the outputs with `git ls-files`,
while `required_paths()` reads the disk. A stray untracked file under `prereg/mu-v1/` or
`data/manifests/` would therefore be required but not listed, and `--hash-only` would report it
as `UNLISTED`. That failure is the intended one: remove the stray file, never add it to the
manifest.

**How it is built.** 05 §4.2 item 1 makes `frozen_paths()` the source of the code list. Plan
Task 15 Step 3's command lists `src/jepa_mu/mu`, `tokenizers.py` and `masks.py` by hand, which
would miss the rest of the closure (§3), and `verify` would then report those files as
`UNLISTED`. The manifest is therefore built from the closure plus the outputs:

```sh
{
  uv run --frozen python -I -c "from jepa_mu.mu.verify import REPO_ROOT, frozen_paths; \
print('\n'.join(str(p.relative_to(REPO_ROOT)) for p in frozen_paths()))"
  git ls-files data/manifests prereg/mu-v1 prereg/predictions-v1.csv \
    prereg/recipes-v1.csv uv.lock
} | LC_ALL=C sort -u | xargs sha256sum > prereg/MANIFEST-v1.sha256
uv run --frozen python -I -m jepa_mu.mu.verify --hash-only   # must exit 0
```

This document is not in the manifest, because it contains the manifest; the commit and the tag
certify it (§2).

```text
2b674acdc3c92db9c8c62aad6204a520e680b7924c514e5cc03892274347863b  configs/backbones/b1.yaml
76dad495f5f7d38524146fc7d177ec84a74fe52aa1fc02385d3daa934927dae6  configs/backbones/b2.yaml
bb034347586f902146e4e65e3986523d07782da0676233ac238a5b0dab444af3  configs/backbones/b3.yaml
69a1b229798c478f769ee16a52d60e22326fbc4875e98447430defe0fbca9212  configs/mu/pipeline.yaml
b8b550d6e4605b5459973026da09fbf9e9b53b59286fbe6769b585805d9a1c2d  data/manifests/adult.json
910bc304ae81388ba6b02164aefec1a0051ffcc6c83acd14f61353ad3dacda96  data/manifests/aloi.json
0521fe807da60952f79d4a2a1ab20aa994cdf733dc0f1901829239bc3269f758  data/manifests/audiomnist.json
eb184c1015da09444ef551397eb76ee0b2a290edff0ede3f539a547bc5093bcb  data/manifests/cifar100.json
e1b25df8d16b642b5a0e023c762cb82e66788c264855586af51cc3b3f1adc5e0  data/manifests/crop.json
a3d8e75d5b6bbca2a004bacfc0249b80a9e4e5914d1dc9c6756da1f224d9c62e  data/manifests/elecdev.json
721df5f49278b3b999d49ce3321a620571328c548d14504000d9598e0df96f1b  data/manifests/forda.json
9f6018e877c11f46c8e20ff90f0685263bef4d1c16a07264cd14b9cf0133ebf0  data/manifests/helena.json
ee3257e2497a4c8c6e8dab46e00af68513dbb0da4d58c39ccf8026bd54dd2fed  data/manifests/higgs.json
8da43184b1b6843b261974e64ac0b5e29de8a8634bee43e50b024e35147800ba  data/manifests/jannis.json
b28a456175919347548b2fe8193a36c6f6183f5f3b85544e31cf56adf2f2a93a  data/manifests/melbournepedestrian.json
61df0076dd1a13523e47d4e2c52526ec2ff8f62b8f40ec797b8c77ce44600276  data/manifests/pendigits.json
fb7a35e1cb8f98f89403eacfaebcdf7b7247452a4e76b90fb0f506f80eaeec32  data/manifests/sc11.json
98c6a5d18eb71f275aad43116066d8b5c020def47ef7f82f526eed39061ee314  data/manifests/sc35.json
bf176ebf13c2947ded5893a006c55ecafa9aed77793299a06aa893e97047b1b2  data/manifests/sc35b.json
e2c3b7749587f6c30959e5883f57566cc703b904efaae294adc0ec480a3c4329  data/manifests/sc35c.json
2116589684255757ca32eb84b879583f5ef28914021c7ae9bd5c0676ef44a338  data/manifests/spokenarabicdigits.json
5d78b7c6ec2f4cfe9fc22683767e4cc196c89ac8ac33f07e576f3645a4365061  data/manifests/starlightcurves.json
c8fcb250ef28c9df7f8d6ad271af9425af5918be29cd676263f3ebc24706c93b  data/manifests/twopatterns.json
195722ba939dd4ce52aa2c5d5ccb3d3e91f8538cb670aa4d880accac8a6dae6a  data/manifests/wafer.json
fb679d50de82e44f0fff7b83d3259c3df36738be47bed861d13434ed8db31c29  prereg/mu-v1/OUTPUTS.sha256
d99c12455011564bd5770ecc7ac35155e8d4ea3aaf627cbe3aeae0cf7e8e2fea  prereg/mu-v1/cells/adult__b1.json
15d15e9c7c8bcc4f1e6512616c27c7830866da75dc5b5d30119161775d4e7cf2  prereg/mu-v1/cells/adult__b2.json
276a0ed501aab95e572b142ae8eabc4ff5fb999e0802f2ee3100cd7cd795da3b  prereg/mu-v1/cells/adult__b3.json
17187dcc8ec5c097fdb0b25c300587b48823e9cc6a8a1788acf77a2a8a8598fe  prereg/mu-v1/cells/aloi__b1.json
139b679aa457752cb38bc7d6205793245d9c474a5aa343c0dae7f8fad03086ea  prereg/mu-v1/cells/aloi__b2.json
c1ec101302378438caa2e5f6ec89e1751b15ec0d466b2f0832b7b962561212bc  prereg/mu-v1/cells/aloi__b3.json
3790012f29449c4685756f3568a50895aa12893b7ff9d22bd5ad7519c7aecdb6  prereg/mu-v1/cells/audiomnist__b1.json
75b5ee3e4703e62e656d76f85f2a99f092073e6e28723b1583546c494e34d827  prereg/mu-v1/cells/audiomnist__b2.json
64b6d113ca7bd72c9097bef6898a2c1114d549b9d4e4533605d4541fc000d1d3  prereg/mu-v1/cells/audiomnist__b3.json
96729aeda23e988c41002976b45e61b88780161a54496264efb1c61b08e021b8  prereg/mu-v1/cells/cifar100__b1.json
dfae37e2b367fbe6686a77b564aedbe3ecdf8c450c730c317825c9b0b5f0a53c  prereg/mu-v1/cells/cifar100__b2.json
3682f9dc067ee7d1cd136be66ccd8f15cdf1495537fe5fd7bcbbba50da35813a  prereg/mu-v1/cells/cifar100__b3.json
6b599293c2f5f9ba0269a7c1ae27f7303083fb533d05027a1cbbe646dd78b4e4  prereg/mu-v1/cells/cifar100ctx20__b1.json
8aeace89e74e00840a67c86cf51f200c4163c19eddbdca8dd556f75d31e799b2  prereg/mu-v1/cells/cifar100ctx30__b1.json
532203d7bab4f73d806f657e4c8e196f63dca6956f5b91aace07c56d45a7fc93  prereg/mu-v1/cells/cifar100ctx40__b1.json
9157860d27b1701d407d822331ab550fbbfd05ef25c25a4b141ca3250d3e61ef  prereg/mu-v1/cells/cifar100ctx50__b1.json
6af02584a25653466680e3a873b3d0166d7ab0cd622387b38699d1055832ad6b  prereg/mu-v1/cells/cifar100ctx60__b1.json
9f37683350158acd450e8fe6e61224b318b81f5238ce546823c14cc5b4a87c93  prereg/mu-v1/cells/cifar100ctx70__b1.json
bf8d50ec5a9fa4111a90b2b8769d23f444a2d19235b6f84f42605f9e520555f0  prereg/mu-v1/cells/cifar100ctx85__b1.json
64b7a3ea2d23deddf23e77acb9ca64b74621b72c5166c0c4ab770e4562471f04  prereg/mu-v1/cells/cifar100pis0002__b1.json
409d2713a2b5f356832b57a6339434b263f2c86aa1ae30e3e398d52ae112d1eb  prereg/mu-v1/cells/cifar100pis0005__b1.json
d9e5fed31c38f6b38ccf66d274d04f38e80435595306a6e04591dc6a74a10d34  prereg/mu-v1/cells/cifar100pis0010__b1.json
90229e2559ef2457004b869235d4682d93d9511be4abf5a1adb509c82e6f12d2  prereg/mu-v1/cells/cifar100pis0020__b1.json
2ff546347d9a5dd63350acc4d0d0d5b2bae37f4ce183ada52f4cb57a1f76e8a6  prereg/mu-v1/cells/cifar100pis0050__b1.json
16760c4f8dddabac2f7f850dbde685ac4615dccf954aa9d51bdd4ccd8f339581  prereg/mu-v1/cells/cifar100pis0080__b1.json
1b06fe44d4aefbff84dbf9543744c7a3c3d5af0af29ae5e6d0334e2e5ea35284  prereg/mu-v1/cells/cifar100pis0100__b1.json
e49b92c767735d83de4f05906d4417976f7e5efb214a0e1d96c563c1cbe87834  prereg/mu-v1/cells/cifar100pis0200__b1.json
007816fc0da48eaeaf7325f8e16f2b4c11a460ce6d1ef0900d1d31976ae4e4cd  prereg/mu-v1/cells/cifar100pis0500__b1.json
38dc96ce437abf0bdcdd4737b79ddf292bccbb0659e415f92c282a2274f3662d  prereg/mu-v1/cells/cifar100pis1000__b1.json
a9d4996ba005d2d6786bc45524585aeb54b9ea02d0e9f5a575f08378acbbed3b  prereg/mu-v1/cells/crop__b1.json
bc1e76848b68cf26a256fa9be182acb15f1353e4180bcb7b6e8fb76c6f199bb3  prereg/mu-v1/cells/crop__b2.json
edd03f3bcbe766db16c6515055da5686086d69b021e39dac6c2d78864bea914b  prereg/mu-v1/cells/crop__b3.json
ab6c3dffb816ed343b3958ea0495078955e6abf5d63c2fa50c23d00cddf9b769  prereg/mu-v1/cells/elecdev__b1.json
148ea71a13ada11b0e71f8862b9a2b26e9512a89b50a1498da102df7c037429c  prereg/mu-v1/cells/elecdev__b2.json
7b801155741b18ee1a90fa9e405de7b8c3ab4272184e206dd306f3b6341af14a  prereg/mu-v1/cells/elecdev__b3.json
e19323ea03ce36a2a16ac362fb8aa46fd19fa5a7bdf1a37ad2903d65bd5ce6cf  prereg/mu-v1/cells/forda__b1.json
0c582185a46a927df7ad20f5be9e6c807cc65813fcc277e474c704b2196c106d  prereg/mu-v1/cells/forda__b2.json
8a07de3a519bce14c8485c9d069069e9a973fab8cea76552097d0d4dc86eda12  prereg/mu-v1/cells/forda__b3.json
1fef21a9a868b750b2f2b725e45649abb49d499aee361e262211f6fcbc50770e  prereg/mu-v1/cells/helena__b1.json
ffea9093d319a4ea6ed368c043471cb0be55e5d4da4085a3bc9effdfd940eec5  prereg/mu-v1/cells/helena__b2.json
4794d2f873857794cf7f368919c596bddfcf8c8478cb326bc3de851b62067366  prereg/mu-v1/cells/helena__b3.json
fba71b8ce6507f6f0e2cfc5bb617e218a84b0748a40b51485f63562c73fc4b04  prereg/mu-v1/cells/higgs__b1.json
b52670d473939fec427c98f725403557976b4892c9425c7e2612bd67069bfb94  prereg/mu-v1/cells/higgs__b2.json
f6697d2e5ffa1c9f759bbb25dc2f5294fe92fbe9455a71d65091cb845d5631a8  prereg/mu-v1/cells/higgs__b3.json
0f7ff8a27069fddcbc1f4477c7afb25840f3cf4a1e26b3f9c1cff18c5bc716fa  prereg/mu-v1/cells/jannis__b1.json
6224a35658c248c42c836bf5aca7e0e7672e11a1a99de974cd8821f5a4f56e6f  prereg/mu-v1/cells/jannis__b2.json
2b990073b5ccb69de10d7fde0ea1f756e106131c71b27df84f921303bd4a0226  prereg/mu-v1/cells/jannis__b3.json
6f49020449df290f2dbab75fe95f0435ac7f86f49e70c3a81041b57169a3a557  prereg/mu-v1/cells/melbournepedestrian__b1.json
b3ac2ba052e7bb942074540e4ba40f9963cc70d0a94cafce174f7ce35902eeaf  prereg/mu-v1/cells/melbournepedestrian__b2.json
7bcf861b5340999881a269fcf694c6666c75f59ee26c93db61befa503e59b4ae  prereg/mu-v1/cells/melbournepedestrian__b3.json
035575998c83bddb544ea9a40f4a293ad62da137495d4af34e79b0da6d525f88  prereg/mu-v1/cells/pendigits__b1.json
227e78b367dfad787451cc40409c891c5d8e508fea9b7c8da287a7aae8eb32c6  prereg/mu-v1/cells/pendigits__b2.json
d6de9ff7ef89ca7405bcefacb2be318de8c57f67cec0778e3b070d45dd998b8b  prereg/mu-v1/cells/pendigits__b3.json
a612daa48984e7d8d4325f2971467e7246d6a06a98560526215423c8ad16d43a  prereg/mu-v1/cells/sc11__b1.json
8350f53ab94040a8994f4cada9b4b0bcdfaa51eaf0bff60deca6c4b7d6a9fbf1  prereg/mu-v1/cells/sc11__b2.json
cf303ff0905c50b499b75fd53be36f78e31e5a0018a08ce13a6e697591861d01  prereg/mu-v1/cells/sc11__b3.json
999e8ed0e8ee5d35997e10b59dff42f13fefc33e793bd04109cd60d0403dda1d  prereg/mu-v1/cells/sc35__b1.json
7fd1ef1cfa62842e74e663052def427d4c5e680b24a8c90c911348b58e91503a  prereg/mu-v1/cells/sc35__b2.json
271a43613a3bb63582a37d329091db52297fdeb43b516483167205feaa635038  prereg/mu-v1/cells/sc35__b3.json
794c1cbd4cd122130e57bb6190ba2b5007f8880d1147696c55033ff779a58d03  prereg/mu-v1/cells/sc35b__b1.json
dd5cee7111259a6f422ba75f168af61bc446fe740e29d5e06b1ebc1d5d1d8c18  prereg/mu-v1/cells/sc35b__b2.json
b0f0906bdf96bd2d1fb056dafb16c7b8455d1074935d97df861d116d759573b4  prereg/mu-v1/cells/sc35b__b3.json
4efc421cf7a63d4b9b29095ee2e5b2bde507f461e61d6f3c07769cea304c8170  prereg/mu-v1/cells/sc35c__b1.json
af4beffd93afd58a163284d63c3f96af93ec81a72423fce2780aa1075f9f07e3  prereg/mu-v1/cells/sc35c__b2.json
4c63424586f5f83bb87872c6ee231fe112ccc9b1dd52e72700abe363415e60e6  prereg/mu-v1/cells/sc35c__b3.json
8e1b946cfd0bb5bd3526cbd44ad99f9107dcd25413ecd3349e9a9130c66b8cd6  prereg/mu-v1/cells/spokenarabicdigits__b1.json
69d2c84b4518fca031e1824efddb843835445ff6fdad41f1e5720b9a9b28d55b  prereg/mu-v1/cells/spokenarabicdigits__b2.json
72de209fbbd3b11a28ccb9c821838e0b9f1c910ee68f1172c609b6321a9647eb  prereg/mu-v1/cells/spokenarabicdigits__b3.json
ee440147cbb4f0281715e229ae174ab77a4ee175b2aed38d2256bc95d53f9824  prereg/mu-v1/cells/starlightcurves__b1.json
9402488303c32e254a4c8e0899b5c8cd9c36473bf1f0f6a8ad87f1c56d4d70a3  prereg/mu-v1/cells/starlightcurves__b2.json
f9c69b832e1f86c4e45bbe603faf0e374f4987adac95868327989f15e18a7ff9  prereg/mu-v1/cells/starlightcurves__b3.json
42b645346873c1a2d4effae9d3bd9ca35c4124a7d2287bad1dc57f97374ffed6  prereg/mu-v1/cells/twopatterns__b1.json
22917a2a39970c87dec2eab4a121e32ed49ce2e93f7ddd1b373cf2e566d0e765  prereg/mu-v1/cells/twopatterns__b2.json
65af377f31acd41efca0db2fadb58b8758c8244776ffec10c18c02ffa4122b0f  prereg/mu-v1/cells/twopatterns__b3.json
5d7ed439920e9537d6735bdd1fb2587c828cc5c608fc66aa2820638aa346ef66  prereg/mu-v1/cells/wafer__b1.json
4545f205dd500be0188f3b4474b2b912c013b9b03ea1573f9a0c4973e0e277fc  prereg/mu-v1/cells/wafer__b2.json
845e798899d939e98fe524346c1922b657915c56c52e4355d1bc46a5455c27b4  prereg/mu-v1/cells/wafer__b3.json
47ceb7f15679d24877b9bcc53559fd500a6ce28ceec69ffcaa369ccd5eb9da1e  prereg/mu-v1/degeneracy_report.json
39b7ce5a49fca449c8af26089ddf5fefa8a7c767b027c227be53cab0abd5cebb  prereg/mu-v1/smoke_pair.json
527a2e591cc18810545402918b1e2ab100c9f171f8bbe967c28bbce1b0d99337  prereg/predictions-v1.csv
f3808f7d6ebb40e3444837fefa0f041f80a080f44384bdd259989abf105fb1c7  prereg/recipes-v1.csv
609501e9e5202b09b49f0142955ca9c666c6148489eac4920750c7d2c7e014e7  src/jepa_mu/__init__.py
ce377bc820fef7a37c5f4f02aa977a2a07dbae8b7b6bc7730b7a8aeff22f637e  src/jepa_mu/data/__init__.py
212d6a94ad7e9d3d1130d1877a658fe9b5fa1efdbca1882804a768e5f97788ef  src/jepa_mu/data/masks.py
c80ab757633ab6baf15df7c227345ecd3181653f39cd012d94f86a6d81f34dbf  src/jepa_mu/data/tokenizers.py
191260d31796a4a9b4f379d1c13a670f54a465aa3ed78bb9890178024be54b86  src/jepa_mu/models/__init__.py
9df62fb61042a7c40e3d4ce58b3ad97e598e641cf10ce57f574cd9e1be2a27f5  src/jepa_mu/models/recipes.py
3196c8738805f8a69e50c401088f853da92de1bdc455031f75b71e0f0b6f3d78  src/jepa_mu/mu/__init__.py
10d55e5349c0a67eb654b6208868bdfb964e1b30730153fdb0f6d507c7f9fed5  src/jepa_mu/mu/aggregate.py
a966eac1746a0eeb1a7e4cc5e699357e2000da02a2ec108383e593c768995dda  src/jepa_mu/mu/controls.py
1504b0b80201460ac963edf0c2ce452bac9f0b857308f0ae5674f5ac8fcc891a  src/jepa_mu/mu/predict.py
bcdc3385b41622a563cf729d3829b45bf1ae1516d23110d3a5ac01a27fcc7dae  src/jepa_mu/mu/predictor_side.py
45326627997028f1395597b8cb13bcaef3e55aac7c4e84108dc17d72bb7809f6  src/jepa_mu/mu/reader.py
c13bc3fff1be16baec9158189c0d7d53a07a5eec4bcf60a78ef25d674a4e4742  src/jepa_mu/mu/spectrum.py
30cdccb62fe0e1caa0df74b3ddf4b2ca4ddbf15a7e7dd6663226f74531fc2536  src/jepa_mu/mu/verify.py
c7d552992a0fde62b842bca662c22e3c305da5a4f806f75d55583c1a99607a9b  src/jepa_mu/utils/__init__.py
56f1df7f591474c1f42f3cd1cf3af4ecb6331d1103546e63b76dff4ec84ca739  src/jepa_mu/utils/hashing.py
0e631c3719238bbecaac708f87a4e24bd89b9188e82669035d3071b62bcc5184  src/jepa_mu/utils/numeric.py
34a206935d75dadcb8759427d6e91991b23a50318d822fbd2f407967374133ee  uv.lock
```

`dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa  prereg/MANIFEST-v1.sha256`
