# Draft — Appendix A: the pre-registration protocol and its audit trail

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft (`6c99ac8`), for the
outcome the scorecard printed (headline B6, with B7, B3 and B5). Apart from §A.4.7, which the
controller writes, no sentence here depends on the outcome. Its placeholders were filled from
gate ledger Entry 22 (the fourth push, received 2026-12-03T17:00:37Z, before the final
scorecard), Entry 17 and the archived activity response it hashes (the `prereg-v1.1` receipt),
Entry 23 (what is not pushed yet), and a re-run of §A.2.3's checks on 2026-12-06. §A.1.2 gains a
row for P7, the fourth push and the scorecard. §A.8 now maps every pointer kind the typeset paper
uses (review M1), and names §7's external-validity threats Z1–Z4. One placeholder remains, for
the release at submission (D13, not yet ruled): whether the remote is opened (§A.2.4).

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in gate ledger Entry 24). §A.4.7 counts four
template deviations, adds the "r2 W3" key (A-I3), says what deviation 1 adds and that the
pre-registration's third consequence of one-epoch parity is not drawn (B-I4), names the abstract
and §1 in the H2 bullet (A-I4), fixes "§3" to "§4.6.3" (A-M3), and lists every change of the fix
round outside §5. §A.3's "C2" is "change C2 of prereg §15 C" (A-M7). §A.8's last sentence says
where the one branch number in the text appears (B-M7). §A.1.3's chart drops its own title line,
which repeated the diagram title, and its title says "18 to 21 November 2026 (UTC)", the date of
its last event, the P3 gate at 23:43Z (DIAG's concern 3); it is re-rendered.

*Earlier revisions.* Drafted 2026-11-30, during phase P4 (SpeechCommands). The grid finishes at P6, and P7
re-evaluates it. A second revision the same day applies referee review r2 (`review-r2.md`, item
CL2): §A.8 maps the paper's internal pointers to their sources. A third, on 2026-12-03 after the
P6 gate, adds the P6 smoke defect to §A.4.4 (Entry 20). A fourth, the same day, brings §A.1.2's
gate table, §A.4.5's status and §A.6's delegation record through Entry 21. A fifth applies the
investigator's rulings D14 and D15 (Entry 17): the controller's name, in "Who is who" and §A.6,
and the paraphrase of Entry 7's message. A sixth applies an independent fact-check, which is
kept outside the repository and listed in
`docs/paper/drafts/reports/2026-12-03-disclosures-r4-report.md` ("Round 5"). It dates the push
statements of §A.1.2, §A.2 and §A.4.5 to `main` at `02175a0`, and adds Entry 17's controller
rulings to §A.6.
This appendix is the paper's account of *when* each prediction, rule
and choice was fixed, and of how a reader can check it. It holds no benefit, correlation or sign
result, and none of the numbers from the two read-only interim reports (§A.5).

**How to read the sources.** Every factual claim names its source:

- "Entry N" is gate-ledger entry N (`results/gate-ledger.md`), the study's append-only record of
  gate events;
- a short hash is a git commit, and `prereg-v1` / `prereg-v1.1` are the two annotated freeze tags;
- "prereg §n" is `prereg/preregistration.md` as frozen at `prereg-v1`; "05", "06" are
  `docs/architecture/05-experiments.md` and `06-engineering.md`;
- "Appendix D" is the reproducibility appendix (compute, environment, determinism, incidents),
  which this appendix cross-references rather than repeats;
- every other pointer kind the paper uses is mapped in §A.8, which is typeset (this note is not).

**Two clocks.** Times written "Z" without a qualifier are UTC by the laptop's clock. The laptop
has no NTP daemon (Entry 7, item 6). Its offset from GitHub's server clock was measured at the
gates: about 328 s behind on 2026-11-18 (Entry 6), 329 s on 2026-11-19 (Entry 7), 327 s and
324 s on 2026-11-20 (Entries 8, 9), and about 320 s at the amendment push that evening (Entry 14).
Times marked "(server)" are GitHub's own. The order of laptop times among themselves is reliable;
their absolute values are not externally attested. The server times are the external evidence.

**Who is who.** "The investigator" is the study's human author. The AI agent that operated the
study was "Claude (Anthropic), run through Claude Code", which this paper calls "the controller"
(the investigator's ruling D14, Entry 17). The controller ran the gates, the queues and the
freeze steps, and ruled where a binding text needed a reading. "Executors" are the implementing
or documenting agents whose pins and readings the controller accepted (prereg §0, "the status
markers"). §A.6 sets out which decisions each of them made.

---

## A.1 The timeline

### A.1.1 Why two freezes, and why an external clock

The study's hypothesis is that μ, computed on a CPU before any training, predicts where JEPA
pretraining helps. A test of it means something only if the predictions, and the rules that will
score them, were fixed before any outcome could have shaped them. The protocol therefore freezes
in two stages (05 §4.2; prereg §1):

- **Stage A, gate G1 (`prereg-v1`).** The μ pipeline, its predictions for every dataset that
  could ever enter the grid (alternates included), the thresholds, the measurement instruments
  and the rules later gates may apply. Fixed before any GPU run.
- **Stage B, gate G3 (amendment 1, `prereg-v1.1`).** Which filed candidates fill the grid, the
  run configs, the queue order, the epoch caps and micro-batches, chosen by a mechanical rule
  that reads only pilot timing. Fixed before any grid run, and never allowed to modify a Stage A
  file.

A git commit's timestamp is written by the machine that makes it, so it can be backdated. Each
freeze was therefore pushed to a private GitHub repository, whose server records when it received
the commit (05 §4.3, honesty note; prereg §2). <!-- USER DECISION: whether the paper names the
private remote; prereg §2 names it. -->

### A.1.2 Every gate, with its commit, tag and receipt

Commit times are git's (laptop clock), converted to UTC. An entry's commit is the commit that adds
the entry; the ledger's rules have each entry name its own commit by subject line, since a file
cannot contain the hash of the commit that adds it (ledger header, "Hashes").

| Gate or event | Ledger | When (UTC, laptop) | Commit | Tag | External receipt (GitHub, server) |
|---|---|---|---|---|---|
| Pre-freeze design checkpoint 1 | Entry 1 | 2026-11-09 | `d25760a` (14:30:46Z) | — | not separate; an ancestor of `8051120`, received 2026-11-18 19:28:02Z |
| Pre-freeze checkpoint 2 (H2's threshold rule; the G3 degradation rule) | Entry 2 | 2026-11-09 | `2cdcda5` (16:36:26Z) | — | as above |
| Correction of Entry 2; the two-threshold budget test | Entry 3 | 2026-11-18 | `b225b76` (10:10:40Z) | — | as above |
| Correction of Entry 3; the G1-checklist list | Entry 4 | 2026-11-18 | `21ed6f9` (10:31:02Z) | — | as above |
| The investigator's G1-checklist decisions | Entry 5 | 2026-11-18, answered 13:02:43Z (Entry 6) | `972a1df` (13:10:18Z) | — | as above |
| P0: μ for all 77 pool cells, on the CPU | Entry 6; prereg §18 | 2026-11-18, 14:25:58Z–14:42:01Z, at `81a9bec` | outputs in `19459bd` (15:00:53Z) | — | as above |
| **G1: μ freeze and pre-registration** | **Entry 6** | **2026-11-18** | freeze commit **`8051120`** (19:22:05Z); entry `c8331e4` (19:45:47Z) | **`prereg-v1`**, tag object `21ffbdc6…`, tagger date 19:22:05Z | **commit `8051120` received 19:28:02Z; last push (the tag) by 19:28:05Z** |
| Pre-G2: delegation; P1 go-live (first GPU run) | Entry 7 | 2026-11-19, ≈ 19:55Z; first GPU charge 19:57:15Z; P1 queue 21:02:27Z | `43edef9`, committed 2026-11-20 12:39:44Z | — | not separate; an ancestor of `8578bfd`, received 2026-11-20 19:50:30Z |
| **G2: pilot P1, smoke pair, thermal re-bench** | **Entry 8** | **2026-11-20**; P1 ran 2026-11-19 21:02:27Z → 2026-11-20 04:24:10Z | `2d24a5d` (12:39:44Z) | — | as above |
| Pre-G3: delegation; disk decisions | Entry 9 | 2026-11-20, ≈ 12:40Z | `11d513a` (12:45:44Z) | — | as above |
| **G3: grid freeze at L0-A** | **Entry 10** | **2026-11-20**, `tools/g3.py` 12:45:52–12:45:55Z | record and grid `c88f9a7` (12:47:58Z); entry `de9e67d` (12:48:19Z) | — | as above |
| **G4: scoop sweep, ruled clean** | **Entry 11** | **2026-11-20**, sweep 12:53:21–12:53:49Z; ruling between 13:02:48Z and 15:55Z | sweep `ea5b3fa` (13:02:48Z); entry `cad5437` (15:55:36Z) | — | as above |
| **Amendment 1 approved and filed** | **Entry 12** | **2026-11-20**, approval between 13:02:48Z and 15:55Z | **`245cfd7`** (15:56:34Z) | **`prereg-v1.1`**, tag object `ed2b2572…`, tagger date 15:56:34Z | **pushed with `8578bfd`; received 19:50:30Z (Entry 14)** |
| Cohort boundary: environment baseline re-recorded | Entry 13 | 2026-11-20, 19:26Z | `abc546b` (19:26:17Z); `5fd93b2` (19:26:36Z) | — | an ancestor of `8578bfd`, as above |
| P2 smoke; the push; P2 go-live | Entry 14 | smoke 19:26:47Z–19:44:24Z; push 19:44:57Z–19:45:00Z; queue launch 19:45:24Z | `8578bfd` (19:38:13Z) | pushes `prereg-v1.1` | `8578bfd` received 19:50:30Z |
| **Phase gate P2** | **Entry 15** | **2026-11-21**, ruling ≈ 16:31Z | `75e3b2e` (16:32:24Z) | — | **not pushed until 2026-11-30:** an ancestor of `5b64eab`, received 12:25:39Z (Entry 17) |
| **Phase gate P3** | **Entry 16** | **2026-11-21**, ruling ≈ 23:40Z | `fa5182f` (23:43:22Z) | — | **as above** |
| P4 smoke passed; P4 starts | Entry 17 | 2026-11-21 | `5b64eab` (23:48:38Z) | — | `main`'s head in that push, received 2026-11-30T12:25:39Z (Entry 17) |
| **Phase gate P4** | **Entry 17** | **2026-12-01**, rulings 08:41:57Z–08:48:22Z | `677663a` (09:00:50Z) | — | an ancestor of `3583f69`, received 2026-12-01T09:40:14Z (Entry 18) |
| **Amendment 2 approved and filed** | **Entries 17, 18** | **2026-12-01**, approval 08:47:55Z | **`9edd1b3`** (09:01:26Z) | **`prereg-v1.2`**, tag object `c2a2aa0e…`, tagger date 09:01:26Z | **pushed with `main` at `3583f69`; received 09:40:14Z (Entry 18)** |
| P5 smoke; P5 starts | Entry 18 | 2026-12-01, smoke 09:24:41Z–09:32:57Z at `de92d61`; queue launch 09:33:33Z | `3583f69` (09:33:15Z) | — | `main`'s head in that push, received 09:40:14Z (Entry 18) |
| **Phase gate P5** | **Entry 19** | **2026-12-02**, ruling ≈ 22:42Z | `aa37131` (22:44:55Z); Entry 18 is `aa89cd8` (22:27:07Z) | — | both ancestors of `e9f3519`, received 2026-12-03T00:14:34Z (Entry 20) |
| P6 smoke, two attempts; P6 starts | Entry 20 | 2026-12-02 23:08Z, smoke #1 at `e9f3519`, failed; 2026-12-03 00:01:57Z–00:04:39Z, smoke #2 at `dd07d05`; queue launch 00:07:07Z | `417348c` (00:04:52Z), on `p6-run`; entry `6ffce70` (07:14:50Z); both merged into `main` as `728799e` on 2026-12-03 | — | ancestors of `dc974bb` (`p6-run`) and of `6c99ac8` (`main`), received 2026-12-03T17:00:37Z (Entry 22) |
| **Phase gate P6** | **Entry 21** | **2026-12-03**, ruling ≈ 09:20Z | `dc974bb` (09:22:12Z), on `p6-run`; merged into `main` as `728799e` on 2026-12-03 | — | pushed as `p6-run` at `dc974bb`, with `main` at `6c99ac8`; received 2026-12-03T17:00:37Z (Entry 22) |
| **P7; the fourth push; the final scorecard** | **Entry 22** | **2026-12-03**: P7's one CPU row ended at 10:55:07Z, at `02175a0`; the scorecard ran once, 16:55:01–16:58:43Z, at `6c99ac8` | `6c99ac8` (`main` after the P6 gate's merges) | — | **`main` at `6c99ac8` and eight branches, the scripts of exploratory analyses E1, E2 and E5 among them, received 17:00:37Z**; the scorecard started about 22 s later by GitHub's clock (Entry 22) |

The tag messages, verbatim in their first lines (`git show --no-patch prereg-v1 prereg-v1.1`):

```text
8051120b2a9126be18909a6e428120b18c9b2bf3; Wed Nov 18 07:22:05 PM UTC 2026; sha256(MANIFEST-v1)=dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa
245cfd7638abcf133322a6cdc8c681edd51faae3; Fri Nov 20 03:56:34 PM UTC 2026; sha256(MANIFEST-v1.1)=cec9087ced7fba5f0de92c8063dc9389938ee3104719f8e73c1178c32b81e396
```

Each message goes on to repeat sha256(`prereg/preregistration.md`), and the `prereg-v1.1`
message also repeats sha256(MANIFEST-v1) and gives sha256 of the amendment file. Each ends with
the clock note: about 328 s (`prereg-v1`) and 324 s (`prereg-v1.1`) behind GitHub's clock.

**Where the receipts come from.** For `prereg-v1`, the prereg named the `created_at` of the tag's
CreateEvent. That list stayed empty through 40 polls, so the receipt is GitHub's repository
activity record instead: the `branch_creation` of the frozen branch with `after` = `8051120…` at
19:28:02Z (server), and the repository's `pushed_at` of 19:28:05Z (server) for the tag push
(Entry 6, "Deviation"). The raw API responses are archived verbatim in `docs/audits/g1/github/`.
A fresh clone *from the remote* at `prereg-v1` then passed the manifest check (124 of 124) and the
full bitwise μ re-run (Entry 6). For `prereg-v1.1`, the receipt is the activity record of the
`push` to `main` and the `branch_creation` of `phase3-grid`, both at `8578bfd`, which descends from
`245cfd7` (Entry 14; `git merge-base --is-ancestor 245cfd7 8578bfd`). Its raw responses are not
archived in the repository. The activity response that carries both records at 19:50:30Z
(server) was fetched on 2026-11-30 with that day's push receipt, and it is kept in the
controller's workspace, which git excludes; Entry 17 records its sha256 (`a870cda6…`).

The scoop sweeps that bracket the grid are part of this record. G4 ran eight fixed arXiv queries
and filed the exact query strings, their result counts and the sha256 of each raw XML response.
One of them, `all:"JEPA" AND submittedDate:[202611020000 TO 202611201253]`, returned 63
submissions (Entry 11). All 109 previously unseen hits were triaged, and the investigator ruled
the sweep clean (Entry 11). The P2 gate re-ran the sweep; the P3 gate fell on the same UTC date
and reused it (Entries 15, 16).

### A.1.3 The same story as a picture

```mermaid
gantt
    accTitle: Freezes, receipts and the first grid phases, 18 to 21 November 2026 (UTC)
    accDescr: P0 computes mu on the CPU on 18 November and prereg-v1 is tagged and received by GitHub that evening. The P1 pilot runs on the GPU from the evening of 19 November to the early morning of 20 November. G3 freezes the grid at midday on 20 November, prereg-v1.1 is tagged mid-afternoon, the P2 smoke runs in the evening, and GitHub receives the amendment just before the P2 queue's first row. P2 and P3 then run, each closed by a phase gate on 21 November.
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %d %b %Hh
    section Stage A
    G1-checklist decisions (Entry 5)      :milestone, e5, 2026-11-18 13:02, 1m
    P0 mu run on the CPU                  :done, p0, 2026-11-18 14:25, 17m
    prereg-v1 commit and tag              :milestone, t1, 2026-11-18 19:22, 1m
    GitHub receipt of prereg-v1 (server)  :crit, milestone, r1, 2026-11-18 19:28, 1m
    section Pilot
    P1 smokes and pilot queue             :done, p1, 2026-11-19 19:57, 2026-11-20 04:24
    section Stage B
    G3 walk (Entry 10)                    :milestone, g3, 2026-11-20 12:45, 1m
    prereg-v1.1 commit and tag            :milestone, t2, 2026-11-20 15:56, 1m
    P2 smoke attempts 1 and 2             :done, s2, 2026-11-20 19:26, 18m
    GitHub receipt of prereg-v1.1 (server) :crit, milestone, r2, 2026-11-20 19:50, 1m
    section Grid
    P2 queue with its power-off           :done, q2, 2026-11-20 19:45, 2026-11-21 14:44
    P2 gate (Entry 15)                    :milestone, g5, 2026-11-21 16:32, 1m
    P3 queue                              :done, q3, 2026-11-21 16:32, 2026-11-21 21:51
    P3 gate (Entry 16)                    :milestone, g6, 2026-11-21 23:43, 1m
```

The two design checkpoints of 2026-11-09 (Entries 1–2) lie off the left edge, and P4 continues
past the right one. The P2 and P3 bars run from each phase's first row start to its last row end
in `results/budget.csv` at `5b64eab`.

### A.1.4 What existed, and what did not, at each freeze

A receipt proves that something existed *by* a time. It cannot prove that something else did not
exist *before* it. The second half of each row below therefore rests on the project's own records,
which a reader can inspect but which the server does not attest.

| Point in time | What existed | What did not exist | Source |
|---|---|---|---|
| `prereg-v1` received, 2026-11-18 19:28:02Z (server) | μ, its secondaries and the H5 controls for all 77 pool cells; the thresholds; the frozen code; 20 hash-pinned dataset manifests; three clean-room re-implementations; a 2026-11-08 GPU benchmark on synthetic tensors | **any training run of any arm on any study dataset, on any device; any GPU-hour charged to the study; any probe fit, accuracy, Δ, CI or sign; any pilot timing** | prereg §18 ("Seen" / "Not seen before the freeze"). The first GPU charge in `results/budget.csv` starts 2026-11-19 19:57:15Z, and the first environment baseline was recorded at 19:56:59Z that day (Entry 7) |
| `prereg-v1.1` tagged, 2026-11-20 15:56:34Z (laptop) | P1's measurements: timing runs, the G2 smoke pair, the thermal re-bench and the Arm S plateau pilots, 7.968 GPU-h in all (Entry 8); the G3 record (Entry 10) | **any grid run; any read of a test split** (P1 never reads one, 05 P1, ruling R15); **any benefit estimate** | Entries 8, 10, 12 ("What was already observed when it was drafted: P1's measurements only") |
| `prereg-v1.1` received, 2026-11-20 19:50:30Z (server) | the above, plus the two P2 smoke attempts: 50-step engineering runs of the 18 P2 shapes. Their probe step scores on validation only, keeps only finiteness and seconds, and never reads the test split | **any finished grid row.** The first P2 row started at 19:45:27Z (laptop), about 17 s after the receipt at the measured ≈ 320 s offset, and finished at 19:48:40Z (laptop), about 19:54:00Z (server). It was a learning-rate sweep point | Entry 14; 06 §7.2; `results/budget.csv` |

Two ordering facts tie the freezes to the runs mechanically. First, the frozen commits are
ancestors of the code every grid row ran: `8051120` → `245cfd7` → `8578bfd` (the P2 start
commit) → `75e3b2e` (P3) → `fa5182f` and `5b64eab` (P4) (`git merge-base --is-ancestor`;
Entries 14–16). Second, no commit after either tag touches a file either manifest certifies
(`git log prereg-v1..5b64eab -- <the 124 paths>` and `git log prereg-v1.1..5b64eab -- prereg/
<the 138 paths>` are both empty at `5b64eab`), and every grid launch re-checks the tags and the
hashes before it trains (Appendix D.1.5, checks PF03–PF07).

---

## A.2 What was frozen at each tag

### A.2.1 The three layers

A file cannot contain the hash of the commit that contains it. The freeze resolves this with
three layers: **hashes certify files, the commit certifies the document, the tag certifies the
commit** (05 §4.3; prereg §2).

```mermaid
flowchart TD
    accTitle: How the two freezes certify themselves
    accDescr: At gate 1, 124 files are hashed into MANIFEST-v1, which is inlined in the pre-registration document; one commit holds all of them, and the annotated tag prereg-v1 stores that commit's hash and the manifest's hash. At gate 3, MANIFEST-v1.1 keeps all 124 lines and adds 14, including the amendment; its commit is tagged prereg-v1.1. GitHub received the first commit on 18 November and a descendant of the second on 20 November.

    subgraph SA["Stage A: gate 1, tag prereg-v1"]
        FA["124 files: code closure, dataset manifests,<br/>uv.lock, μ outputs"] -->|sha256sum| MA["MANIFEST-v1.sha256<br/>dcbe8ea4…"]
        MA -->|"inlined in prereg §19"| PR["preregistration.md<br/>b946e3a8…"]
        MA --> CA["commit 8051120"]
        PR --> CA
        CA -->|"its hash and both sha256 in the message"| TA["annotated tag prereg-v1<br/>object 21ffbdc6…"]
    end
    subgraph SB["Stage B: gate 3, tag prereg-v1.1"]
        FB["14 new files: amendment, g3.json, cells.csv,<br/>6 queues, 5 config manifests"] -->|sha256sum| MB["MANIFEST-v1.1.sha256<br/>138 lines, cec9087c…"]
        CB["commit 245cfd7"] -->|"its hash and four sha256 in the message"| TB["annotated tag prereg-v1.1<br/>object ed2b2572…"]
        MB --> CB
    end
    MA -->|"all 124 lines kept unchanged"| MB
    CA -.->|ancestor of| CB
    TA -->|push| GA["GitHub received 8051120<br/>2026-11-18 19:28:02Z, server"]
    TB -->|"push, with 8578bfd"| GB["GitHub received 8578bfd<br/>2026-11-20 19:50:30Z, server"]
```

*Why a manifest, when git already hashes every file?* Three reasons. Git's object ids are SHA-1,
and the manifest uses SHA-256. The manifest is a plain list that `sha256sum -c` and the μ
pipeline's own `verify --hash-only` can check without trusting git (prereg §19). And its
completeness is enforced: `verify` reports as `UNLISTED` any output, dataset manifest or code
file that should be listed and is not, so an output cannot silently drop out of the freeze
(prereg §15 A15, §19). Everything else in the freeze commit's tree, the specs under `docs/`
included, is pinned by the commit id alone; where the prereg summarizes a spec, the spec *at the
freeze commit* is the full statement (prereg §0).

### A.2.2 The manifests, line by line

| | `prereg/MANIFEST-v1.sha256` | `prereg/MANIFEST-v1.1.sha256` |
|---|---|---|
| Tag | `prereg-v1` → `8051120` | `prereg-v1.1` → `245cfd7` |
| Lines | **124** | **138** |
| sha256 of the manifest | `dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa` | `cec9087ced7fba5f0de92c8063dc9389938ee3104719f8e73c1178c32b81e396` |
| Code | 21 files: the computed import closure of `jepa_mu.mu.*`, plus the tokenizer and mask modules and every file under `configs/mu/` and `configs/backbones/` (prereg §3) | unchanged |
| Data | the 20 dataset manifests `data/manifests/*.json`, each pinning its raw and processed bytes by sha256 (prereg §18) | unchanged |
| Environment | `uv.lock` | unchanged |
| Predictions and recipes | `prereg/predictions-v1.csv` (sha256 `527a2e59…`), `prereg/recipes-v1.csv` | unchanged |
| μ outputs | 80 files under `prereg/mu-v1/`: 77 cell files, `degeneracy_report.json`, `smoke_pair.json`, `OUTPUTS.sha256` | unchanged |
| Added at G3 | — | 14 files: `prereg/amendment-1-g3-grid-freeze.md` (`cc41fc19…`), `results/g3/g3.json` (`f5747be3…`), `results/cells.csv`, the six queues `configs/queues/p2a.csv`…`p7a.csv`, and the five per-phase config manifests `configs/runs/MANIFEST-p2.sha256`…`MANIFEST-p6.sha256` |
| Certified by the tag message, not the manifest | `prereg/preregistration.md`, sha256 `b946e3a800bbcb6a0103f8e1ed631007d403b9d5d2ef0f660e610ff0acb4e0f7` (it contains the manifest, so it cannot be listed in it) | the same, and the amendment's hash again |

Sources: prereg §3 and §19; Entries 6 and 12; the amendment's closing list; the tag messages. The
counts check: 21 + 20 + 1 + 2 + 80 = 124, and 124 + 14 = 138. MANIFEST-v1.1 is a superset: every
one of MANIFEST-v1's 124 lines appears in it unchanged (Entry 12). The five config manifests form a
second layer. They pin the 366 grid run configs, 135 + 45 + 45 + 135 + 6 for P2 to P6, so the
138-line manifest pins every config through them.

### A.2.3 How a reader checks the hashes

The commands below need only git and coreutils. `git worktree add` checks a tag out into its own
directory, so the clone's own checkout is not touched. (`git archive <tag> | tar -x -C <dir>` does
the same without registering a worktree.)

```sh
# 0. A clone of the released repository (Appendix D.7, step 1).
git clone <release-url> jepa-mu && cd jepa-mu

# 1. The tags. Each message names its commit, the UTC date and the hashes.
git show --no-patch prereg-v1 prereg-v1.1
git rev-parse prereg-v1 'prereg-v1^{commit}' prereg-v1.1 'prereg-v1.1^{commit}'
#   expect 21ffbdc6d4aa95b91b6757f3b2abcab91d1509d0  8051120b2a9126be18909a6e428120b18c9b2bf3
#          ed2b257253fac0dfdaf64f8d6b3ccaea95faed98  245cfd7638abcf133322a6cdc8c681edd51faae3

# 2. Each tag in its own worktree.
git worktree add ../check-v1  prereg-v1
git worktree add ../check-v11 prereg-v1.1

# 3. Gate 1. First the manifest's own hash, then every file it lists.
cd ../check-v1
sha256sum prereg/MANIFEST-v1.sha256 prereg/preregistration.md
#   both must equal the hashes in prereg-v1's tag message
sha256sum -c prereg/MANIFEST-v1.sha256        # 124 lines, every one "OK"

# 4. Amendment 1. The same, plus the superset and the config layer.
cd ../check-v11
sha256sum prereg/MANIFEST-v1.1.sha256 prereg/MANIFEST-v1.sha256 \
          prereg/preregistration.md prereg/amendment-1-g3-grid-freeze.md
#   all four must equal the hashes in prereg-v1.1's tag message
sha256sum -c prereg/MANIFEST-v1.1.sha256      # 138 lines, every one "OK"
comm -23 <(sort ../check-v1/prereg/MANIFEST-v1.sha256) \
         <(sort prereg/MANIFEST-v1.1.sha256) | wc -l      # 0: no v1 line changed or vanished
for p in 2 3 4 5 6; do sha256sum -c --quiet configs/runs/MANIFEST-p$p.sha256 && echo "p$p ok"; done

# 5. Nothing certified moved afterwards (run from the clone).
cd ../jepa-mu
git log --oneline prereg-v1..HEAD   -- $(cut -c67- ../check-v1/prereg/MANIFEST-v1.sha256)          # empty
git log --oneline prereg-v1.1..HEAD -- prereg/ $(cut -c67- ../check-v11/prereg/MANIFEST-v1.1.sha256) # empty

# 6. Clean up.
git worktree remove ../check-v1 && git worktree remove ../check-v11
```

The second `git log` in step 5 is empty unless a later numbered amendment has been filed, in
which case it lists exactly that amendment's commit, and the amendment says what it changed.
We re-ran the checks on 2026-12-06 against `6c99ac8`, the commit of the final scorecard, reading
the tagged trees through git. Both manifests' own hashes equal their tag messages; every line
checks out (124 for MANIFEST-v1, 138 for MANIFEST-v1.1, and 135, 45, 45, 135 and 6 for the P2–P6
config manifests); no v1 line changed; the first `git log` in step 5 is empty, and the second
lists only `9edd1b3`, amendment 2 (§A.1.2).

*Why step 3 hashes the manifest before checking it.* `sha256sum -c` alone shows only that the
files match *a* manifest. Comparing the manifest's own hash with the tag message, and with the copy
inlined in prereg §19, ties that manifest to the tag and to the document. That closes the one gap
the completeness check leaves: an output deleted from both the disk and the manifest (prereg §19,
"The blind spot"). `tests/test_prereg.py::test_manifest_inlined` checks the inlined copy
mechanically.

Going further, prereg §2 ("How a skeptic checks it", step 4) rebuilds the pinned environment and
re-runs the μ pipeline bitwise against the filed outputs, and Appendix D.7 gives the steps to
retrain. Bit-identity is claimed on this machine only (prereg §2; Appendix D.3.1).

**The ledger itself** is append-only by rule, not by mechanism. A reader can list every line ever
removed from it with
`git log -p --format='commit %h' -- results/gate-ledger.md | grep -E '^-' | grep -v '^---'`.
At `5b64eab` the removed lines are of three kinds:

- the one-time revision of Entry 1, made before Entry 2 existed and documented in Entry 1's own
  revision note (`2cdcda5`);
- the rolling `<!-- Next: … -->` comment that sits after the newest entry;
- two placeholder lines inside the newest entry, replaced by the outcome they announced: Entry
  13's "the replacement runs next … filled in below once written" (replaced in `5fd93b2`, 19 s
  after the entry's commit) and Entry 14's "Attempt 2: recorded below once it has run" (replaced
  in `193490a`).

No recorded fact was edited. The last two kinds are nonetheless edits of committed text, which the
ledger's header rule ("never edit or delete a past entry") does not allow for. Entry 24 records
both completions as corrections.

### A.2.4 What the hashes and receipts prove, and what they do not

- **They prove *what* was frozen.** Anyone holding the repository can recompute every hash above.
- **They prove *when*, only up to GitHub's word.** The receipts are GitHub's own timestamps,
  copied into the repository by the project. The remote is private, so no outsider can query it
  now, and GitHub's short-lived event lists cannot be re-fetched later (prereg §2).
  `[[TBD: whether the remote is opened at submission (D13, not yet ruled)]]`
- **They cannot prove a negative.** That no GPU run preceded `prereg-v1`, and no grid run preceded
  `prereg-v1.1`, rests on the project's records: the budget ledger, the GPU logs, the environment
  baselines and the queue consoles (§A.1.4).
- **The manifests pin the μ pipeline and the grid's configs, not the training code.** Which code
  each attempt ran is recorded per row (`code_commit` in `results/budget.csv`). A phase starts only
  after its smoke has passed at that exact commit, and the queue halts if `HEAD` moves (Entry 14;
  Appendix D.1.5). A fix to training code mid-grid is an amendment (05 §4.4; §A.4.5).
- **External timestamps arrive in batches, at the pushes.** After the amendment push (`8578bfd`)
  the next four pushes were received on 2026-11-30 at 12:25:39Z, on 2026-12-01 at 09:40:14Z, on
  2026-12-03 at 00:14:34Z and on 2026-12-03 at 17:00:37Z (Entries 17, 18, 20, 22; §A.1.2).
  Between pushes, an entry is attested by local git only. The P2 and P3 gate entries had no
  external timestamp for more than eight days. Entries 20 and 21, made on `p6-run` and merged
  into `main` as `728799e`, received theirs with the fourth push, which carried `main` at
  `6c99ac8` and `p6-run` at `dc974bb` (Entry 22). No commit after `6c99ac8` has been pushed yet,
  Entries 22 and 23 included (Entry 23).

---

## A.3 Amendment 1: the grid freeze

**What it is.** `prereg/amendment-1-g3-grid-freeze.md`, generated by `tools/gen_configs.py` from
G3's record and filed byte for byte from the draft committed in `c88f9a7` (Entries 10, 12). The
draft's sha256 in Entry 10 and the filed file's sha256 in Entry 12 are the same,
`cc41fc1933623f60c0839671c43fe37e33e4236812440b93d118fd2ab5d6bff5`.

**The rule that decided it** (prereg §12.2; 05 G3). G3 re-budgets the whole grid from P1's measured
rates and walks a pre-registered ladder of combinations, L0-A, L0-B, … L2-C, choosing the first one
that passes both budget tests: (i) the projected training matrix ≤ 180 GPU-h, and (ii) the all-in
projection, which adds the learning-rate sweeps and fixed-horizon continuations, ≤ 240 GPU-h. Each
level is a pre-listed cut: SpeechCommands is subsampled first (A → B → C within each level), then
the costliest tabular slot is dropped (L1), then the sweep is cut to two points (L2). The rule was
built across the pre-freeze checkpoints: the degradation rule in Entry 2, the two-threshold test
and the cut order in Entry 3 (correcting Entry 2's "total spend"), a correction in Entry 4, and
the tabular-slot rule confirmed in Entry 5. It was frozen in `prereg-v1`.

**How it ran** (Entry 10). `analysis.g3.walk` read exactly 12 hashed inputs, all of them P1
records: the measured rates, the thermal baseline, the budget ledger, the evaluation timing and the
eight Arm S pilot summaries (`results/g3/inputs.sha256`). It returned **L0-A**: test (i) 131.441 GPU-h and test
(ii) 153.911 GPU-h. Every later combination in the walk would also have passed; the walk stops at
the first that does. The sweep
is two points because 05 §5.3's 25 GPU-h rule compares the 3-point sweep's estimate, 32.433 GPU-h,
against 25 h, not because of L2. All three tabular primaries were feasible, so there was no swap
and no drop, and SpeechCommands stays at its full variant (SC-A). The record, `g3.json`, was
byte-identical to a dry run made earlier the same day, and so were all generated configs
(Entry 10, "Cross-checks").

**What it changed** (Stage B only; the amendment's "What changed"). The choices above; the tabular
epoch caps from P1's time-cap rule; micro-batch 256 for every cell and arm that trains; the 26-row
`results/cells.csv` (24 grid cells and 2 anchor cells), whose row positions seed every grid run;
the six queues and 366 run configs; and the 30 *frozen readings*. A frozen reading is a place
where the frozen text admits two implementations, written down with the one chosen, before any
grid data existed (the amendment, "The frozen readings"; Entry 9). Some readings bear on verdicts,
for example how a computed statistic that ties a threshold to within 1e-9 is compared with it
(RD-B9). None moves a threshold.

**What it did not touch.** No Stage A file changed (Entry 12):

- MANIFEST-v1 (`dcbe8ea4…`) is carried whole inside MANIFEST-v1.1;
- `prereg/preregistration.md` keeps its hash `b946e3a8…`, so the thresholds of prereg §5 are those
  of `prereg-v1`;
- `prereg/predictions-v1.csv` keeps its hash `527a2e59…`, so every filed μ, and the per-domain H2
  threshold θ\*_dom computed from μ alone at P0, are unchanged. θ\*_dom is never recomputed, even
  after a swap or drop (Entry 2, B1);
- the 21 code files of the μ pipeline are unchanged.

**When, and on what evidence.** The draft was committed at 12:47:58Z, the investigator approved it
between 13:02:48Z and 15:55Z, and it was filed and tagged at 15:56:34Z (Entries 10–12). The
approval is its own ledger line, as 05 §4.4 requires: "2026-11-20 · approver: the user (the
repository owner) · amendment 1" (Entry 12). The amendment states what had been observed: "P1's
measurements and nothing else: no grid run has started, so no benefit data exists." The 30 readings
it files were confirmed under delegation (§A.6). They were written during the Phase-3 build. Their
last substantive edit, to RD-D8 (how phase-gate budget projections split Arm P's measured
time-ratio), was committed at 23:02Z on 2026-11-19, after P1's thermal re-bench and its first
smoke-pair run had finished (`d91aa7b`; `results/budget.csv`). That edit concerns budget
bookkeeping at later gates, not a threshold or a G3 choice, and no benefit data existed at any
point before P2 (Entry 12). Entry 9's own wording, that the readings were "filed during Phase 3,
before any P1 measurement existed", is therefore not exact: line citations in RD-B6, RD-B7, RD-B10
and RD-D8 were added at 22:28Z (`bfa0d27`) and RD-D8 was edited at 23:02Z, after the re-bench
ended at 22:02Z. Entry 24 records the correction.

**The amendment-0 series was never used.** The prereg reserved `amendment-0-g1-confirmations.md`
(tags `prereg-v1.0.n`) for any rejection of the G1 confirmations, to be filed before any GPU run
(prereg §2, §16.4). None was filed, because the confirmations were accepted as written (Entry 7;
§A.6). No such file or tag exists.

---

## A.4 Deviations, corrections and evidence fixes

### A.4.1 Before the freeze: the deviations log

Prereg §15 lists every place where the frozen pipeline, its inputs or its rules differ from what a
binding file, a spec, the upstream code or the plan said earlier. It has four parts:

- **A (25 rows):** changes found while building the data layer and the μ core, all made before
  P0's outputs existed, except two spec halves of one row (A24) that landed after the outputs had
  been read;
- **A′:** the estimator's deliberate departures from the upstream implementation (prereg §15 A′;
  07 §5);
- **B (15 rows):** rulings that changed the reading of a binding text, each labelled by who ruled
  (the investigator, the controller, or an executor reading the controller accepted);
- **C (10 rows):** every rule change made *after* P0's outputs were written, each with what had
  been observed at the time.

Part C is the one a skeptic should read first. P0 computed μ, and no benefit data existed then or
at any point before P2. From 14:58:54Z on, when the controller first read P0's outputs, the rule
changes were made by parties who had seen μ, so each is listed with its timing. None moves a
threshold, a filed prediction or θ\*. One of them, change C2 of prereg §15 C, was motivated by
μ's values; it adds a
readout labelled exploratory that can never decide a hypothesis (prereg §15 C, "Why this is not a
forking path"). The investigator's answers to the eight closure questions came at 14:57:05Z and
14:58:35Z, after P0 had written its outputs but before the investigator or the controller had seen
any of them (prereg §15 C1; `docs/audits/g1/timeline.md`).
The frozen set itself did not change after P0: no commit from `81a9bec` (where P0 ran) to the
freeze touches a certified file other than the outputs P0 added, and the diff from the freeze
candidate `f21e44b` to `8051120` over all 124 paths is empty (Entry 6; prereg §15 C; checked again
for this appendix with `git log` and `git diff`).

### A.4.2 At the freeze: one procedural deviation

The receipt source changed from the CreateEvent the prereg named to the repository activity record
(§A.1.2; Entry 6, "Deviation"). The substance is unchanged: a server-side time for the exact commit
frozen.

### A.4.3 Corrections made by later entries

Because the ledger is append-only, an error is corrected by a new entry that names the old one.
Entry 3 corrects Entry 2 (the budget wording), Entry 4 corrects Entry 3 (how often the two-point
sweep can act), and Entry 6 corrects Entry 5 (which consequences were the investigator's decisions
and which were the executor's, and the controller's narrowing of the one-sided-domain trigger from
resolvable cells to grid cells, which prereg §16.4 item 14 calls "outcome-blind") and the ledger
header's stale section references. §A.2.3 lists the only
in-place edits.

### A.4.4 Three smoke defects

Three times a phase smoke failed on a defect in the smoke itself, not in training: P1's first smoke
compared a per-process allocator counter that legitimately differs across processes (Entry 7);
P2's first attempt read a learning-rate sweep's by-design blank validation cells as non-finite
(Entry 14); and P6's first smoke built its shapes from a base run that combined the fixed-horizon
continuation (`horizon.hfix`) with the smoke's own `max_steps` cut, which the trainer refuses
(Entry 20). Each was fixed in test, check or smoke-harness code and followed by a passing smoke
before the phase started. The first two fixes were proven on the failed attempt's own artifacts,
the third by regression tests that failed before the fix and passed after. None changed what any
run computes: the P6 fix touched the smoke harness, which no manifest certifies, and left the
training code and every P6 config as they were. Like P1's fix (Entry 7), it went on a run branch,
`p6-run`, so P6 ran at `417348c` on that branch; the merge into `main` was approved at the P6 gate
(Entries 20, 21) and made on 2026-12-03 as `728799e`. Appendix D.3.4 gives the detail.

### A.4.5 The determinism-capture defect: an evidence fix, not an amendment

**What happened.** The training loop was meant to record every determinism warning that PyTorch
emits under `warn_only`, and the phase smoke fails a shape that records one. The capture matched
only PyTorch's generic wording, so the fused attention backward's differently worded warning was
never recorded. The smokes' "0 determinism warnings" was blind at every attention shape. It was
found on 2026-11-21 at 16:40Z, during P3 (Entry 16). Appendix D.3.5 tells the engineering story in
full; this section is about how it was classified.

**The rule it could have fallen under.** 05 §4.4: "A training-code bug found mid-grid is fixed on a
new commit and filed as an amendment. The amendment lists the affected runs (those whose code path
the fix touches) … The affected runs are re-executed from step 0 with their original seeds."

**The ruling.** The investigator chose "Fix during P4, no amendment" (Entry 16). P4 runs the
unchanged code. The fix is built and reviewed in a separate worktree during P4 and merged after P4
and before the P5 smoke. It is ledgered as an evidence fix, not a §4.4 amendment, and disclosed in
the paper (Entry 16).

**Why the classification is defensible.** §4.4 defines the affected runs as "those whose code path
the fix touches". Read literally, that is every run, because every run executes the training loop
the fix edits. The ruling reads the rule by its purpose instead: affected runs are re-executed so
that no result mixes runs computed by different code. Under that reading the question is whether
the fix changes what any run computes. Three pieces
of evidence say it does not:

1. **The diff touches no computation.** The loop's change only routes warnings to the event log;
   it sets no torch flag, selects no attention backend and reads no new config field (06 Flag 28
   and `99-redteam-report.md` §10.6, on branch `fix/det-capture` at `195104c`).
2. **CPU before/after, bitwise.** One real training run, `p1-forda-b1-jepa-s0` for 20 steps on
   fake FordA data, was trained at `fa5182f` (before) and at `a3bb7fb` (the fix's training-path
   code). Every tensor and array of `init.pt`, `primary.pt` and the three checkpoint files is
   bitwise identical, 1,445 leaves in `ckpt/last.pt` alone (weights, best weights, optimizer state
   and RNG states). Of the non-tensor leaves only two differ, a timer and the recorded commit id,
   and `train_log.csv` differs only in its timing columns. As a control, `init.pt`
   and `primary.pt` of the same run differ in all 378 weight tensors, so the comparison does see a
   change (06 Flag 28, same branch).
3. **CUDA, at the warned-about kernel.** On 2026-11-21 a measurement script enumerated the grid's
   50 distinct (dataset, backbone, arm) shapes from its 366 committed configs and ran the 34 that
   contain attention, built with the training code's own builders, flags, bf16 autocast and
   micro-batch 256. All **34 of 34** gave one digest of the loss, the teacher targets and every
   gradient over 10 repeats. The profiler shows the flash kernels running, and a negative control
   with injected noise is detected. The reason is structural: the longest sequence in the grid is
   64 tokens, one key block, so the backward has no atomic-add reduction to reorder (Entry 16;
   `results/determinism/2026-11-21-sdpa-cuda/cuda_result.json`, whose summary reads
   `shapes_run 34, bitwise_ok 34`, with 16 shapes skipped for having no attention).

Since the runs already made are exactly what the fixed code would compute, §4.4 has no "affected
run" to re-execute. What the fix changes is the evidence trail: what is recorded, and how a smoke
judges it.

**What the classification costs, stated plainly.**

- *Evidence.* The per-run record of determinism warnings that the engineering spec promised does
  not exist for P1–P4; it survives only in raw child logs (Appendix D.3.5). The P1–P4 smokes'
  determinism check was blind at attention shapes.
- *Scope of the proof.* That the CUDA training path is unchanged is argued from the diff, not
  measured on CUDA, because P4 holds the GPU; the P5 smoke is the new check's first CUDA run. The
  34-shape test repeats one step inside one process; the cross-process GPU resume test covers two
  recipes (Appendix D.3.5; 99 §10.6).
- *Compute.* 85 s of GPU time for the measurement, uncharged and disclosed (Entry 16), and at
  most about 0.025 GPU-h per later CUDA smoke (06 Flag 28, on the fix branch).
- *Timing.* The ruling came after both read-only interims existed (§A.5). The classification
  selects no run by its outcome, but it is a discretionary act made after the peeks.

**Status as of `main` at `02175a0` (2026-12-03).** The fix was merged into `main` as `7b8b244`
on 2026-12-01, after the P4 gate and before the P5 smoke, as ruled. Entry 18 records the merge,
with a docs follow-up (`a2ad23f`) that names where the record lives for P1–P4 and from P5 on;
Entry 17 records the corrected scope (the P1 and P4 smokes were blind too). The P5 smoke, the new
check's first CUDA run, found all 12 of its attention shapes bitwise identical, and the P6 smoke
found both of its shapes so (Entries 18, 20; Appendix D.3.5).

### A.4.6 The P2 variance review, as a mechanism

The phase-gate checklist treats a cell whose seed-to-seed standard deviation exceeds 4 points, twice
the planning envelope's upper end, as a *review trigger, not a threshold change*. The review "may
only look for a bug (§4.4) or record the fact. It never changes thresholds, seeds or arms" (05 §5.5,
item 3). At the P2 gate one cell, `pendigits__b1` Arm P, triggered it (Entry 15). The review checked
that the three seeds' resolved configs differed only as designed, that each run was a single
attempt with finite losses, and that the probe was not the source; it traced the spread to the
representation at the primary checkpoint. Its explanation is a mechanism of the frozen protocol:
the plateau rule stops on validation JEPA loss, which bottoms out early, while the representation's
rank is still climbing steeply, so a few epochs' difference in the stop moves the checkpoint along a
steep curve. The rule was re-traced and had run exactly as written (02 A15; prereg §10.7). The fact
was recorded and nothing changed; the pre-registered fixed-horizon read is the protocol's own
sensitivity analysis for this case (Entry 15). The investigator ruled on the gate. No numbers from
the review appear here, because the review sits beside the read-only interim (§A.5).

### A.4.7 After the results: deviations from the results template and the pre-written framings

Every sentence of §5 was chosen before any result, from a pre-committed results template, and
filled without rewording (`docs/paper/drafts/results-template.md` §0.7). A sentence that had to
change after the results is a deviation, logged with its old and new text in the template's §11.
There are four.

- **H5's one-epoch clause (template T-H5-1).** The template's sentence for control C6 among H5's
  deciding controls said that control C6 "ranks benefit as well as |U| or better", and that "the
  paper leads with the mediator chain and theory scoping". For this outcome both statements are
  false:
  - **The point estimate favours |U|.** Δρ̂ = 0.1866 puts |U| ahead of control C6; only the
    one-sided 90% lower bound, −0.0909, is at or below 0. The template had assumed that a
    falsifying bound comes with a non-positive Δρ̂, and did not foresee this case.
  - **The mediator-chain lead belongs to another branch.** The pre-declared framings attach the
    pre-registration's mediator-chain reframe to the branch where H1 and H2 both pass. This
    outcome resolved to the mixed branch instead (§5, "The decision tree").

  The new sentence keeps the verdict, both numbers, "|U| is not shown to beat it", and the
  pre-registered consequence that this parity, in the pre-registration's scoring, removes the
  "before any training" headline. It adds the pre-registration's own reading of "ties or beats"
  as "not shown to beat". It does not make the pre-registration's third consequence of one-epoch
  parity, that "collapse diagnostics, not the a-priori theory, carry the predictive power"
  (prereg §5 H5), because the data do not support it here: control C6's pooled |ρ| with benefit is
  0.0223 (H1's ρ_pooled minus Δρ̂, 0.2089 − 0.1866), and §5.6 says so. A first version of the
  sentence also said that "the data do not show control C6 ranking benefit as well as |U|"; that
  clause compared the two in |U|'s favour, which no test did, and it was deleted. The deviation was
  made on 2026-12-06 and amended the same day (Entry 24).
- **The sign of Δ (an added sentence in §5.1).** The template had no sentence for the sign of the
  pre-registered outcome measure. §5.3 says that each domain's resolvable cells "all have the same
  true sign" without naming it, so the text never said that JEPA pretraining lost. The added
  sentence counts the signs of the printed Δ̂ and the resolvability flag: all 19 sign-resolvable
  cells and 23 of the 24 cells have Δ̂ < 0. It adds no statistic and no interpretation.
- **A wrong pointer in §5.4.1, and the same pointer in §6.2.** "(Appendix D)" pointed to the
  compute appendix. The re-implementation checks it names are in Appendix A.9.2. (The §6.2
  pointer is not a template sentence; it is listed here because it is the same fix.)
- **A key in Appendix C (template T-E2, mandatory clause).** "W3" became "r2 W3", the key that
  Appendix A.8 maps to the referee review r2.

The other sections were drafted before any result, as one block for every outcome framing
(`docs/paper/branch-map-v2.md`, approved by the investigator on 2026-11-30), and were assembled
after the results by keeping the resolved blocks and filling their placeholders. The pre-result
drafts remain in the repository at `6c99ac8`. Where a kept sentence was false for this outcome, or
left a result unstated, it was changed. Each change is listed here, including those made after
two whole-paper reviews of the assembled draft:

- **Corrections of statements that were false for this outcome.**
  - **The anchor, in §1 and §6.2.** "The anchor cells did not show the early rank growth" became
    "did not both show": one anchor cell showed it, and the qualifier needs both (§5.4.1).
  - **The scoping reading, in the abstract, §1, §6.2, §8 and §7.** With anchor OK false, the tree
    does not adopt H4's scoping reading of the first link's failure (§5.4.1). Yet §1 stated that
    reading as fact ("The initialisation-time estimator or the theory does not transport there"),
    §6.2 argued inside it ("Two readings fit"), §8 gave its two causes ("so we say both"), and
    the abstract offered only those two causes. §1, §6.2 and §8 now give it as H4's
    pre-registered reading, keep the anchor sentence that withholds it, and say that an
    implementation fault is not made less likely. The abstract adds "The CIFAR-100 anchor check
    also did not pass, so a wrong instrument, a theory that does not transport and an
    implementation fault remain open." §7's summary row for threat C1 adds that, with anchor OK
    false, a null cannot be separated from an implementation fault either, and threat C1's body,
    which said "The paper says both", now gives both causes as H4's pre-registered reading, which
    the tree does not adopt here. §1's paragraph on what
    each outcome would mean now says that a first-link failure is a scoping result only "if the
    anchor check passes", as the tree's row 1 requires.
  - **"Theory-scoping null", in Methods Table 4, §6.2 and §8.** §5.4 prints H4's verdict word,
    "returns a theory-scoping null", while §5.4.1 and the tree withhold the tree row of that name.
    Table 4's H4 row now glosses the label: the paper reads it as "the theory does not transport
    there" only under tree row 1, which needs anchor OK. §6.2 says that §5.4 prints H4's label for
    these domains, "theory-scoping null", and that without anchor OK the tree does not adopt it as
    a reading, and §8 reports the failure "as H4's verdict only, not as the tree's scoping
    result". §5 is unchanged.
  - **Why H2 is underpowered, in the abstract, §1, §6.4 and §8.** In the abstract and §1 the
    pre-written sentence gave only the counts ("19 of 24 cells resolvable, 0 domains scored"); in
    §6.4 and §8 it said "too few cells were sign-resolvable", "a statement about the design's
    resolution" and "needs more seeds per cell". Each became the actual reason: 19 of 24 cells
    resolved, but in every domain the resolvable cells shared one sign, so no domain could be
    scored (§5.3).
  - **What the nulls are evidence of, in §6.2.** "This is weak evidence of absence" covered both
    confirmatory nulls. It now applies to H1 only. An underpowered H2 is no evidence about sign
    prediction.
  - **What the grid reports, in §6.4.** "where it helped, where it hurt, and where seed noise left
    the sign open" implied cells where pretraining helped; no sign-resolvable cell has Δ̂ > 0
    (§5.1). Item 6 now gives the sign at the pre-registered checkpoints.
  - **How far the realistic Arm S cap reading reaches, in §6.3.** "30 Arm S primary checkpoints
    move" read as if many finals moved. With the share re-measured on the GPU, a final's
    checkpoint moves in four cells, one final in each, and the other 26 are LR-sweep points; the
    paragraph now says so and gives the proxies' size, 0.0267–0.1343 points (Appendix C).
  - **Sentences that said more than the data show.** In the abstract, "that governs early JEPA
    collapse" became "proposed to govern early JEPA collapse". In §6.2:
    - "What the theory's extension earned is read from which hypothesis passed, if either"
      became "Neither passed, so the extension earned no confirmatory support here";
    - "its phase reading was not tested; it did not fail" became "…was not tested, and H2 gives
      no verdict on it, for or against";
    - the decoupling the theory assumes, "loose on our time-series and audio inputs", is now
      "loose on every primary dataset except Helena and Jannis", as §6.3 and threat C6 say (Adult's
      filed residual is 0.161);
    - the interaction share is "a property of the benefit grid in effect-size units, not of
      sampling noise", with the range of d's scale, the pooled seed SD, 0.1169–8.3623 points (it
      said "not of noise").

    In §6.4, "a clean falsification" became "a procedurally clean falsification", and "What a null
    shows" now says what each statistic did not do: |U| did not rank the benefit, and f could not
    be scored.
  - **Directions written for a positive Δ, in Methods §4.3.3 and threat C3.** A budget-censored
    cell's benefit "may overstate the gap to a fully trained Arm S" became "its Δ may be higher,
    more favourable to Arm P, than against a fully trained Arm S". "A stronger or longer-trained
    Arm S could change Δ's sign in any cell" became "would lower Δ, so it could change the sign
    only of `forda__b3`".
  - **Facts and pointers.** In §6.1, "during the last training phase" became "during phase P4".
    In §8, a pointer to a scorecard table that the paper does not have became "§5". In §1, the
    compute and run-count sentence was made exact, and the scoop query's pointer, "(query and hash
    in Appendix D)", became "(query in Appendix A.1.2)". In Appendix D.1, the largest peak VRAM,
    stale since P6, became 1.846 GiB (the P6 anchor finals), and the list of smoke peaks now runs
    through P6.
  - **Methods' description of tree row 4, in §4.6.3.** It quoted the code label's word "ties" as
    the paper's wording for the one-epoch reframe. The paper states the reframe in H5's own terms
    instead.
  - **Labels.** In §A.3, "C2" became "change C2 of prereg §15 C", which is neither control C2 nor
    threat C2. The captions and axes of Figures F3 and F5 write the count |U|, not μ. The
    abstract's "we make no sign claim" became "no sign-prediction claim", because it follows the
    sentence that states the sign. §A.8 now says where
    the one branch number in the text appears. In the diagrams: Figure F1's last timeline box
    read "P2–P7: grid and probes", although P6 is the CIFAR-100 anchor, outside the grid, and it
    now reads "grid, anchor (P6) and probes"; the chart in §A.1.3 was titled "to 22 November",
    and its last event is the P3 gate on 21 November; the Methods diagram's title wrote "mu" for
    μ.
- **Additions.**
  - **The sign of Δ.** The fact of the §5.1 sentence above is stated once each in the abstract,
    §1 and §8, and in §6.2's "For practitioners"; each says that it is the sign at the
    pre-registered checkpoints.
  - **Where Arm P was read.** The paper's own pre-declared outputs give the context of that sign,
    and it is now stated, with the counts on both sides: in §1, that Arm P's checkpoint fell inside
    or at the end of its learning-rate warm-up in 45 of 72 runs, and that no pre-registered
    analysis separates that rule from the objective, so the negative sign is attributed to
    neither; in §6.3, a paragraph labelled exploratory and descriptive (exploratory analysis E2a's
    counts for both arms, Arm S's 22 of 120 beside Arm P's 45 of 72; Δ_fix above Δ in 22 of 24
    cells, but still negative in 19 and positive in 5; Arm P below its cell's
    random-initialisation floor in 11 of 24), which attributes the negative Δ to neither the
    checkpoint rule nor the objective; in §6.4, that at the one other pre-registered read Δ_fix is
    negative in 19 cells and positive in 5; in threat I2, the realised count
    in place of "How many cells are affected is not known"; and in Appendix B, a second table of
    per-arm accuracies and floors, so that the floor count can be checked.
  - **H5 in the Discussion (§6.2).** The resolved headline block had no H5 sentence. The added
    one uses the pre-written per-control wording, with control C6's point estimate.
  - **One paragraph on the exploratory analyses (§6.3).** It restates only the reading rules that
    `docs/paper/exploratory-plan.md` fixed before any result, with numbers from Appendix C. It
    now also quotes exploratory analysis E2b's pre-declared readings, with the L2 values at both
    checkpoints and "control C6 looks stronger at the fixed horizon" with δ_C6 = −0.5509, as a single-seed, fixed-horizon,
    exploratory read and not as H5's verdict.
  - **Why H2 was not decided by noise, in §1 and §6.2.** After the pre-registered forecast, §1
    and §6.2 add that here H2 was underpowered for a different reason: 19 cells resolved, all
    with one sign. §6.2's three paragraphs on known risks to H2 (the pretrained arm's seed
    variance, tabular noise, the audio spread) each add that the risk did not decide H2 here.
  - **Context.** §6.2 adds that the tabular interval of the first link lies wholly below 0.
    Threat C2 adds the attentive-minus-linear gaps at Arm P seed 0's primary checkpoint. Methods §4.1.1 defines the cell
    identifiers, and §3.4 names its first one in words. The caption of Figure F2 adds that the d interval is not the resolvability test.
- **Two removals.** The abstract printed "the results are mixed" twice. Its second sentence, from
  the headline block, was dropped. And when the review fixes took the abstract over its 250-word
  budget, the abstract draft's own pre-declared overflow step (c) shortened the release sentence
  to "We release the grid with every seed."; the priority claim it drops stands in §1
  (contribution 2).

All of these changes were made on 2026-12-06 by the controller, under the investigator's
delegation (§A.6), the last of them after the two whole-paper reviews. Entry 24 records them.

---

## A.5 Interim discipline

**What the interims were.** At the P2 and P3 gates, and only there, the analysis code ran in a
read-only interim mode over the cells then complete: a per-cell benefit table, a sign and
resolvability table, and the within-domain rank correlation for each domain whose cells were all
complete. Each report is stamped at top and bottom "READ-ONLY INTERIM — thresholds frozen at
prereg-v1" and was appended to the ledger under its gate (Entries 15, 16). The files are
`results/interim/p2-20261121T144609Z.md` (sha256 prefix `415920dc968e`, committed in `193490a`) and
`results/interim/p3-20261121T215229Z.md` (prefix `70c5c7c6b28f`, committed in `d7b0f04`). The paper
quotes none of their numbers.

**Why they exist.** They were planned in the specs at the freeze commit (05 at `8051120`: the P2
"read-only interim", the P3 "two-domain interim", and checklist item 7 of §5.5). The phase order
front-loads the cheap domains so that "an early, cheap reality check" exists before the expensive
blocks run (05 §1.1), and the interims are that check's record. The price is that partial outcomes
were seen.

**Why they are powerless.** 05 states the principle: "nothing downstream (thresholds, slots, caps)
may change in response — interim peeks are honest only if they are powerless" (05, P2). The
mechanisms that make it true:

1. **No decision rule reads them.** The grid was chosen at G3 from timing alone, before any grid
   data (§A.3). The degradation ladder that can still cut work later is triggered only by the budget
   projection, acts in a frozen order, and each step is its own amendment that needs the
   investigator's written approval (05 §5.5 item 4, §5.6, §4.4). The variance review may only look
   for a bug or record a fact (§A.4.6).
2. **Every lever is frozen and re-checked at launch.** The thresholds are in `prereg-v1`, the queues
   and configs in `prereg-v1.1`, and every launch re-verifies the tags, the manifests and each run's
   config hash before it trains (Appendix D.1.5, PF03–PF07). Reordering the queue to chase
   promising-looking cells is forbidden as "outcome peeking by scheduler" (06 §8.4, item 3).
3. **The code cannot turn a peek into a verdict.** In interim mode the scorecard evaluates no H1–H5
   verdict and no decision-tree branch, writes no export, by default writes only
   `results/interim/{phase}-{utc}.md`, and refuses an output named `scorecard.md`
   (`src/jepa_mu/analysis/scorecard.py`, module docstring, "--interim"). The verdicts are
   computed once, after P7 (05 §8.1).
4. **Any later change must declare the peek.** An amendment states what had already been observed;
   one filed after partial results must say so, and the analysis treats whatever it touched as
   exploratory (05 §4.4; prereg §2).

**What is not enforced.** The investigator and the controller read both interims. The discretionary
acts that followed them are listed in the threats section (§7, S6): the P2 variance review, the
evidence-fix ruling of §A.4.5, the disk-pruning decisions, and the writing of this paper. None
changed a threshold, seed, arm, rule or computation, but none was blind.

---

## A.6 Delegation disclosure

The study was operated by an AI agent, "Claude (Anthropic), run through Claude Code", which this
paper calls "the controller" (D14, Entry 17), under the investigator's direction. Three ledger
entries record delegation to it: Entries 7 and 9 each record a delegation, and Entry 12 records
that amendment 1 files readings confirmed under the second. Each says the paper must disclose
it, and this section does.

**What was delegated.**

1. **The G1 confirmations (Entries 6, 7).** At the freeze, prereg §16.4 listed 18 rules that were
   not the investigator's decisions: executor readings, executor pins and controller rulings,
   frozen as written and "pending the user's confirmation". The investigator had asked the
   controller to proceed autonomously at 17:59:38Z, and the freeze went ahead before the
   investigator had reviewed them; Entry 6 records this, and the prereg required the review before
   any GPU run. On 2026-11-19, just before the first GPU run, the controller explained why a GPU
   stop existed, and the investigator replied with a one-line message lifting the rule and allowing
   the GPU and CPU to be used as the controller wished. Entry 7 keeps the message's exact words
   and records it as an explicit delegation; the paper paraphrases it and cites the ledger, as
   the investigator ruled (D15, Entry 17). The controller then took each recommendation of the
   review page unchanged: the 18 confirmations, three readings and the pilot additions were
   confirmed, so no amendment-0 was filed. The other items on that page were operational. Entry 7
   states: "The user did not review prereg §16.4 items 1–18 … item by item."
2. **The 30 Phase-3 readings (Entry 9).** Before G3 the investigator chose, from a multiple-choice
   prompt, the option to delegate the readings to the controller. The option's own text said that
   each recommendation would be taken unchanged and that the paper must disclose the delegation.
   All 30 readings were confirmed as filed, along with several operational items. The investigator
   decided the merges, the push and the disk plan directly (Entry 9). Before this entry the
   controller had seen a dry run of G3, whose result the real G3 then reproduced byte for byte
   (Entries 9, 10).
3. **Amendment 1's contents (Entry 12).** The investigator approved amendment 1 personally. The 30
   readings inside it are those confirmed under delegation, as Entry 12 notes.

**Who decided what, in one table.**

| Decision | Decided by | Source |
|---|---|---|
| Design rulings, the H2 threshold rule, the G3 degradation rule and budget test | the investigator | Entries 1–3 |
| The G1-checklist decisions; H2's two-domain minimum; the closure answers Q1–Q8; freezing the P0 finding as filed; the private remote | the investigator | Entries 5, 6; prereg §16.1–§16.3 |
| The 18 G1 confirmations | written by executors or the controller; confirmed by the controller under delegation | Entries 6, 7 |
| G2's verdict | a mechanical rule, run by the controller | Entry 8 |
| The 30 Phase-3 readings | written by executors; confirmed by the controller under delegation | Entry 9 |
| G3's choice | a mechanical rule | Entry 10 |
| G4: scoop or clean | the investigator, on relevance paragraphs drafted by an analyst agent from the fetched abstracts and read by the controller | Entry 11 |
| Approving amendment 1 | the investigator | Entry 12 |
| Re-recording the environment baseline at the cohort boundary | the investigator | Entry 13 |
| Fixing the P2 smoke's check and re-running it | the controller, under the investigator's standing approval to start P2 after a passing smoke | Entry 14 |
| The P2 and P3 phase gates | the mechanical checklist, and the investigator for each ruling | Entries 15, 16 |
| Evidence fix rather than amendment | the investigator | Entry 16 |
| Two procedural rulings during P4, on 2026-11-30: a rule for relaunching after the EC power clamp (incident 4), which the controller corrected the same day because it did not protect the Arm P finals, whose own GPU-seconds set cap_S, so a final trained under a clamp would have made cap_S too generous to Arm S; and arming the power guard | the controller | Entry 17 |
| The P4 phase gate, in Calls A–C: the variance and throughput reviews, the analysis and disclosure rulings D6–D11 and D17–D26, how the paper names the controller and treats the delegation (D14–D16), and a warn-only queue check at login (D27) | the mechanical checklist, and the investigator for each ruling | Entry 17 |
| Approving amendment 2 | the investigator | Entry 17 |
| Filing amendment 2; the four merges, the P5 smoke and launch, the push | the investigator's P4-gate ruling, carried out by the controller | Entry 18 |
| Four procedural rulings around P5: excluding the frozen `prereg/` from the formatter; letting the CPU cool before the smoke; relaunching after the first heat halt; holding the queue after the second | the controller | Entry 18 |
| The physical fix for P5's heat halts, and the rule that any later heat halt gets a cool-down and a relaunch | the investigator | Entry 18 |
| The P5 phase gate, with D28 (the thermal margin for P6) and the Arm S cap/clock finding | the mechanical checklist, and the investigator for each ruling | Entry 19 |
| Fixing the P6 smoke's harness on a branch and smoking again, instead of holding P6 | the controller | Entry 20 |
| The P6 phase gate, the order of the final scorecard's steps, and pruning the failed P6 smoke's checkpoints | the mechanical checklist, and the investigator for each ruling | Entry 21 |

Where the investigator ruled through a multiple-choice prompt, the controller wrote the options and
marked one "(Recommended)". The investigator chose the marked option at G4, for amendment 1, at
the P2 and P3 gates and for the evidence fix (Entries 11, 12, 15, 16). The investigator also chose
it in every question asked at the P4, P5 and P6 gates, amendment 2's approval included
(Entries 17, 19, 21).

The controller's own rulings are of a different kind: procedural calls made while a phase ran.
Entries 18 and 20 list them with the cost if the ruling was wrong. Entry 17 also records one that
was wrong, the relaunch rule, and corrects it the same day in an append-only block. By the
entries' own account, none touched the frozen files or a run's configuration (Entries 17, 18,
20).

**Why this matters, and what limits it.** A delegated confirmation is a weaker check than a human
reading each item, and the paper says so (§7, S6). The delegation is not confined to bookkeeping:
five of the 30 readings are labelled "stakes: verdict" in the amendment (RD-B1 to RD-B4 and
RD-B9), and the G1 confirmations include how H1, H2, H4 and H5 treat undefined or one-sided cases
(prereg §16.4 items 11, 14 and 15). Two facts bound the risk. Every delegated item was written, and
visible in the repository, before any benefit data existed: the G1 confirmations before any GPU
run, the readings before any grid run (§A.1.4; prereg §16.4). And the thresholds, the filed
predictions and the rule for θ\* were not delegated: the thresholds are quoted verbatim from the
binding research question (prereg §5), θ\*'s rule is the investigator's ruling (Entry 2), and the
predictions are the frozen code's output (prereg §7). Entries 7 and 8 carried the open item
"re-read the delegated confirmations". It dropped out of the entries from Entry 9 on without a
closing line, and the investigator closed it at the P4 gate as "delegated, not re-read; disclosed
in the paper" (D16, Entry 17). This section is that disclosure.

Some operational items could not be carried out at all, because they need root, which the
controller does not have: a hold on the GPU driver and kernel packages, a time-sync daemon, and a
read of the kernel log after an unexplained CPU divergence (Entries 7, 9, 14). At the P4 gate the
investigator closed the time-sync daemon and the kernel-log read as "not done, disclosed", had
the clock offset measured at each gate instead, and ruled out any system package update until P6
ended (D23, Entry 17; Appendix D.1.4).

---

## A.7 Reusing the protocol

The protocol needs no service beyond a free private git remote. A study on one machine can adopt it
whole. The checklist below is ordered as a study would meet it.

**Before any expensive run (Stage A).**

- [ ] File predictions for *every* candidate that could ever enter the grid, alternates and swap
      targets included, so that no later swap needs a fresh prediction (05 §4.2 item 3).
- [ ] Freeze the thresholds verbatim, together with every rule that can still change the design:
      the degradation ladder, the swap rules, and the measurement and training protocol (05 §4.2).
- [ ] Compute the frozen code set from the import graph rather than listing it by hand, and make the
      checker refuse a manifest that omits a required file (prereg §3, §19).
- [ ] Hash the code, the data manifests, the lock file and the outputs into one manifest. Inline it
      in the pre-registration and put its hash in an annotated tag's message, with the commit hash
      and the UTC date (05 §4.3).
- [ ] Push at once to a remote that records receipt times, and archive the raw API responses
      (Entry 6). Measure the local clock against the server's at every gate.
- [ ] Mark every rule by who made it: the human's decision, the operator's ruling, an implementer's
      pin or reading, or the spec (prereg §0).
- [ ] Keep a deviations log, with what had been observed at each change (prereg §15).

**Between the freezes (Stage B).**

- [ ] Let the pilot read timing only, never a test split (05 P1, R15), and let a mechanical rule
      with hashed inputs choose the grid (Entry 10).
- [ ] File the grid choice as a numbered amendment whose manifest is a superset of the first, with
      the human's written approval as its own ledger line (05 §4.4; Entry 12). Reserve a separate
      amendment series for rejected confirmations, so it cannot collide with the grid freeze
      (prereg §2).
- [ ] Push the amendment before the first grid run, and record the receipt (Entry 14).

**During the grid.**

- [ ] Re-verify tags, manifests and config hashes at every launch (Appendix D.1.5).
- [ ] Gate every phase with a fixed checklist whose review triggers may only find a bug or record a
      fact (05 §5.5).
- [ ] If you peek, make the peek powerless in code and say who saw it (§A.5).
- [ ] Classify each mid-study fix by one test: does it change what any run computes? If it does, it
      is an amendment with re-runs; if only what is recorded changes, show that with a bitwise
      before/after and disclose it as an evidence fix (§A.4.5).
- [ ] Disclose every delegated confirmation, and to whom it was delegated (§A.6).

**Where we fell short, so that you need not.**

- [ ] Archive the raw receipt for *every* tag. Ours exists for `prereg-v1` only (§A.1.2).
- [ ] Push after every gate, not only at the freezes. Our phase gates have no external timestamp
      (§A.2.4).
- [ ] Run a time-sync daemon, or measure the offset at each gate as we did (Entry 7).
- [ ] Do not commit placeholders inside ledger entries; append the outcome as a new line instead
      (§A.2.3).
- [ ] Close every delegated item explicitly, by a dated line saying whether it was re-read (§A.6).

## A.8 Project-internal references

The paper's parenthetical pointers, such as "(07 D13)", "(RD-B8)", "(Entry 6)" or "(closure Q8)",
name the study's own specifications and records. They tell a reader where each fact or rule is
written down, so that it can be checked. The text never needs them to be read. The table maps
each kind of pointer to its home in the released repository. "At `prereg-v1`" means the file as
frozen at that tag (commit `8051120`); "at `prereg-v1.1`" means as frozen at the amendment tag
(commit `245cfd7`); §A.2 gives the hashes.

| Pointer | What it names | Where it lives |
|---|---|---|
| "01" … "07", with "§n" | the seven design specifications | `docs/architecture/01-model.md` … `07-mu-estimator.md`, at `prereg-v1` |
| "07 D*n*", "07 R*n*" | decision D*n* of the μ-estimator specification, D1–D15, or an item R*n* resolved inside one (R5 sits in D5) | `07-mu-estimator.md` §4 |
| "07 App. A", "07 App. B" | its data-free sanity check, and its oracle numbers | `07-mu-estimator.md`, appendices A and B |
| "07 Flag *n*", "06 Flag *n*" | an item a specification flagged for the red-team review | the "Flags" section at the end of each specification |
| "scope risk *n*" | a scope risk recorded under 07 D9 | `07-mu-estimator.md` §4, D9 |
| "02 A*n*", "closure register A*n*" | a pre-freeze work order of class A, and where it was applied | `docs/superpowers/phase2-prep/closure-register.md` §3; the spec named before it |
| "05 R*n*", "02 R*n*", "plan ruling R*n*" | a Phase 2 plan ruling, recorded in the specification it changed | `05-experiments.md` or `02-training.md`, at the line citing it |
| "99 §*n*", "red-team ruling *n*" | the red-team audit of the specifications; a ruling is one of the numbered issues it found and fixed | `docs/architecture/99-redteam-report.md`: the numbered issues in §2; §10 holds the Phase 3 findings, added after the freeze |
| "G1" … "G4" | the design gates | `05-experiments.md` §1.2 and §4 |
| ladder items, "L0-A" … "L2-C" | the degradation ladder and its levels | `05-experiments.md` §5.6; the frozen order in prereg §12.2 |
| "SC-A", "SC-B", "SC-C" | the SpeechCommands variants that nest inside each ladder level | prereg §12.2; amendment 1 |
| "prereg §*n*", "prereg §*n* H*k*" | a section of the pre-registration | `prereg/preregistration.md`, at `prereg-v1` |
| "closure Q*n*", "Q*n* gloss" | the investigator's answer to pre-freeze closure question Q*n* (Q1–Q8), and the gloss written into the hypothesis it reads | prereg §16.2; the glosses in prereg §5 |
| "closure register D*n*" | a class D item of the closure register: work deferred past the freeze | `docs/superpowers/phase2-prep/closure-register.md` §5 |
| "R-a" | a controller ruling on the H5 clauses, which reads the investigator's Q6 answer | prereg §5 (H5, the glosses after Q6) and §15 part C |
| "amendment 1" | the grid freeze | `prereg/amendment-1-g3-grid-freeze.md`, at `prereg-v1.1` |
| "RD-A*n*" … "RD-D*n*" | one of the 30 readings filed with amendment 1, each implemented with no switch | amendment 1, "Readings"; the same text is `analysis.frozen.READINGS` in the frozen code |
| "Entry *n*" | gate-ledger entry *n* | `results/gate-ledger.md`, append-only |
| "D*n*" alone, mostly with an Entry | a ruling of the investigator: D1–D27 are the P4 gate page's questions, ruled in Call 1 (2026-11-30) and Calls A–C (2026-12-01), with D13 left for submission; D28 was ruled at the P5 gate | Entry 17 (D1–D27; the questions are §2 of `docs/paper/drafts/reports/2026-11-30-p4-gate-decision-page.md`) and Entry 19 (D28) |
| "ruling A3", "B3", "C4", "ADJ-1b"; "code note A*n*"; "N*n*" | a controller ruling on the analysis code, a code note, or an open item (N1–N5) | Appendix A.10.2; the investigator confirmed the rulings at the P4 gate (D6–D9 and D17, Entry 17); N3's report is `docs/paper/drafts/reports/2026-11-30-n3-matching-bias-report.md` |
| "PF01" … "PF11" (and "PF07b") | a check of the launch preflight | Appendix D.1.5 |
| "RQ:*n*", "pr:*n*" | line *n* of the research question, or of the pre-registration | `research/question/research-question.md`, `prereg/preregistration.md`, both at `prereg-v1` |
| "am1:*n*" | line *n* of amendment 1 | `prereg/amendment-1-g3-grid-freeze.md`, at `prereg-v1.1` |
| "experiment-design §*n*", "decision memo" | the planning documents that preceded the specifications | `research/question/experiment-design.md`, `decision-memo.md` |
| "constraints" | the hardware feasibility rubric every design choice was checked against | `research/constraints.md` |
| "outline §*n*", "outline item *n*", "outline §4, B*n*" | the paper's outline, written before the experiments: §4 sets out the claims under each outcome branch, §7 numbers the threats it planned | `docs/paper/outline.md` |
| "r2 W*n*", "r2 F*n*" | an item of the referee review r2 of the drafts: a methodological weakness (W) or a finding on fidelity to the pre-registration (F) | `docs/paper/drafts/review-r2.md`, §6 (W) and §3 (F) |
| "digest B G*n*", "digest B T*n*" | a gap (G) or a test case (T) in the Phase 3 preparation digest of the analysis code | `docs/superpowers/phase3-prep/digests/B-analysis.md`, §4 (gaps) and §6 (test cases) |
| "exploratory analysis E1" … "E5" | an exploratory analysis declared before any final result (E5 added on 2026-11-30 and ruled in at the P4 gate, D19) | `docs/paper/exploratory-plan.md` |

Two families of labels reuse letters. H5's controls are C1–C6, while the threats of §7 are
labelled C1–C7 and Z1–Z4; §7 writes the controls as "control C*n*" and the analyses as
"exploratory analysis E*n*". The backbone families are B1–B3, while the outline's outcome
branches are also numbered from B1; the paper names a branch by its verdicts, and a branch number
appears only inside the source key "outline §4, B*n*" (once, in §5.3), which points to the
outline's text for that branch.

---

## Why it's written this way

*A note for the reader of this draft (the investigator), not for the paper.*

- **A pre-registration is a claim about time.** Every section here answers one question: could
  this have been chosen after the data that could have moved it? So each fact carries its time,
  its commit and its source, and the appendix separates what a server attests (the two receipts)
  from what only our own records show (the absence of earlier runs). Reviewers trust the second kind
  less, and they are right to; saying which is which earns more trust than blurring them.
- **The commands are there to be run.** A skeptic should not have to trust our word that 138 lines
  check out. Every check in §A.2.3 was run for this draft and passed: on `git archive` copies of
  the two tagged trees (used instead of `git worktree add`, so the live checkout's `.git` was not
  written while P4 runs), with the history checks run against `5b64eab`.
- **Defects and delegations are written as facts, in the ledger's own terms.** The capture defect,
  the delegations, the in-place ledger completions and the gaps in our receipts are all here. A
  protocol appendix that lists only what went right reads as advertising, and the point of this one
  is that others can reuse the protocol knowing where it is weak.
- **Classification arguments are shown, not asserted.** "Evidence fix, not amendment" is a judgment
  call. The appendix quotes the rule it might have fallen under, states the test it applied, gives
  the three pieces of evidence, and then lists what the classification costs and what it does not
  prove, so that a reader can disagree on the merits.
- **No interim numbers, and no outcome-dependent wording.** The interims and the variance review
  appear as mechanisms only. Nothing here depends on how the scorecard comes out, so this appendix
  holds under every branch of the outline.
- **Ledger discrepancies are flagged, not silently fixed.** Where git disagrees with a ledger
  sentence (the readings' timing in Entry 9, the two placeholder completions, the unclosed re-read
  item), the paper text follows git and an HTML comment tells you where a correction entry would
  help. Whether to file those entries is your call.
