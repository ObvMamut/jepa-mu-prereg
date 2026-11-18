# GitHub receipt for `prereg-v1` (raw API responses, verbatim)

**Why this exists.** A local commit timestamp can be backdated. An independent server's record
of when it *received* the freeze is better evidence (05 §4.3 honesty note; prereg §2). The
remote is private, so nobody outside the project can query it now. These files are the
project's own copies of GitHub's answers. They are self-reported, and that is the limit of
the evidence (prereg §2).

Every file here is the unmodified body of a `gh api` response. Each was fetched with the
existing `gh` login, and no new credential was used. Times inside the files are **GitHub's
server clock**. Times in this README are the **laptop clock**, which read ≈ 328 s behind
GitHub's on 2026-11-18 (`../timeline.md`).

| File | Request | Fetched (laptop clock) | What it shows |
|---|---|---|---|
| `repo.json` | `gh api repos/ObvMamut/jepa-mu-prereg` | ≈ 19:22:40Z, right after the push | `"private": true`; `created_at` 2026-11-18T19:27:54Z; `pushed_at` 2026-11-18T19:28:05Z. The last push received was the tag push (branch pushed first, tag second) |
| `git-refs-tags-prereg-v1.json` | `gh api repos/ObvMamut/jepa-mu-prereg/git/matching-refs/tags/prereg-v1` | ≈ 19:22:41Z | `refs/tags/prereg-v1` → tag object `21ffbdc6d4aa95b91b6757f3b2abcab91d1509d0`. That object's message names commit `8051120b2a9126be18909a6e428120b18c9b2bf3` and sha256(MANIFEST-v1) `dcbe8ea4…c99aa`. The ref itself carries no time |
| `activity.json` | `gh api "repos/ObvMamut/jepa-mu-prereg/activity?per_page=100"` | 19:43:3xZ | `branch_creation` of `refs/heads/phase1-p0`, `after` = `8051120b…`, i.e. the freeze commit, with **`timestamp` 2026-11-18T19:28:02Z**. This is GitHub's own record of when it received the freeze commit |
| `events.json` | `gh api repos/ObvMamut/jepa-mu-prereg/events` | last at 19:43:3xZ | `[]`. Polled 40 times, every 30 s, from 19:23 to 19:43Z. The events list stayed empty, so the CreateEvent the prereg named as the receipt (prereg §2) was not available. See gate-ledger Entry 6, "Deviation" |

**How to read it.** GitHub received commit `8051120` at 19:28:02Z by its own clock, and it
received the tag push by 19:28:05Z (`pushed_at`). The tag `prereg-v1` points at that commit.
Once the repository is opened, anyone can check that the remote's `prereg-v1` points at the
commit its message names, and that the commit's tree passes the manifest check (prereg §2
steps 2–4). That establishes *what* was frozen. *When* rests on these server timestamps.
