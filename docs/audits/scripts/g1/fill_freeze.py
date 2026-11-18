"""Fill the prereg's three [TBD-FREEZE] placeholders at the freeze (plan Task 15).

Usage: .venv/bin/python -I fill_freeze.py <repo_root> <freeze_date YYYY-MM-DD>
Each replacement must match exactly once; otherwise the script aborts without writing.
"""

import hashlib
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
date = sys.argv[2]
assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date), date
prereg = root / "prereg" / "preregistration.md"
manifest_path = root / "prereg" / "MANIFEST-v1.sha256"
text = prereg.read_text(encoding="utf-8")
manifest = manifest_path.read_text(encoding="utf-8")
assert manifest.endswith("\n") and len(manifest.splitlines()) == 124
digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def sub_once(pattern: str, repl: str, s: str, name: str) -> str:
    rx = re.compile(pattern, re.DOTALL)
    hits = rx.findall(s)
    if len(hits) != 1:
        sys.exit(f"{name}: expected 1 match, found {len(hits)}")
    return rx.sub(lambda _m: repl, s, count=1)


# 1. Status paragraph + its placeholder.
status = (
    f"**Status: FROZEN.** Frozen at gate 1 on {date} UTC. The freeze commit, which contains "
    "this file's final version, is tagged prereg-v1; the tag message carries that commit's "
    "hash and sha256(prereg/MANIFEST-v1.sha256) (05 §4.3 step 4). Earlier drafts of this file "
    "exist in the history and are not the pre-registration."
)
import textwrap  # noqa: E402

status = textwrap.fill(status, width=95, break_on_hyphens=False) + "\n"
text = sub_once(
    r"\*\*Status: DRAFT, not frozen\.\*\*.*?\[TBD-FREEZE: replace the status paragraph above.*?"
    r"Then delete this placeholder\.\]\n",
    status,
    text,
    "status",
)

# 2. arXiv line (inside a list item: two-space indent).
arxiv = (
    "  v1 is the latest version: published 2026-10-01T18:16:38Z and updated "
    "2026-10-01T18:16:38Z (arXiv's clock; no revision); queried 2026-11-18T18:30:38Z (laptop "
    "clock); the feed is archived as `docs/audits/g1/arxiv-2610.02344-atom.xml` (`0713a78`)."
)
text = sub_once(
    r"  \[TBD-FREEZE: one line: the latest version, its published and updated times, and the "
    r"query\n  time\.\]",
    arxiv,
    text,
    "arxiv",
)

# 3. Manifest block + sha256sum line.
block = f"```text\n{manifest}```\n\n`{digest}  prereg/MANIFEST-v1.sha256`\n"
text = sub_once(
    r"\[TBD-FREEZE: the full contents of `prereg/MANIFEST-v1\.sha256`.*?checks both\.\]\n",
    block,
    text,
    "manifest",
)

assert "TBD-FREEZE" not in text, "a placeholder is left"
prereg.write_text(text, encoding="utf-8")
print(f"filled 3 placeholders; sha256(manifest) = {digest}")
