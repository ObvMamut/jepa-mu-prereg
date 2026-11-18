"""The pre-registration quotes every H1-H5 threshold verbatim (plan Task 15 Step 1; 05 §4.2 item 2).

`research/question/research-question.md` §4 is the binding source of the thresholds. The
pre-registration (`prereg/preregistration.md`) is the frozen, timestamped copy a reviewer
reads. If the two ever disagree, the frozen copy no longer certifies the binding text. So this
test parses §4 programmatically at run time and never holds the text itself: an edit to the
binding file, or to the prereg's copy, fails it.

What counts as a paragraph. In §4, each hypothesis (`### H1 ...` to `### H5 ...`) is a list
of top-level markdown bullets. The two that carry thresholds start
`- **Quantitative prediction.**` and `- **Falsification...**` (H4's reads
`- **Falsification (localizing, not global).**`). A paragraph is that bullet line plus its
indented continuation lines. It ends at a blank line, at the next top-level bullet, or at an
indented `>` gloss, because the glosses are commentary on the threshold, not the threshold.

What "verbatim" means here. Both sides are compared after collapsing every whitespace run to
one space, so re-wrapping a line or changing its indentation does not count as a change, and
every other character, including the bold label and the markdown emphasis, must match. The
prereg must therefore copy each paragraph as a list item, not as a `>` blockquote: the `>`
prefixes would sit inside the collapsed text and break the match.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_QUESTION = REPO_ROOT / "research" / "question" / "research-question.md"
PREREG = REPO_ROOT / "prereg" / "preregistration.md"

SECTION_HEADING = "## 4. Hypotheses"
HYPOTHESIS_HEADING = re.compile(r"^### (H[1-5]) ")
THRESHOLD_BULLET = re.compile(r"^- \*\*(Quantitative prediction|Falsification)\b[^*]*\*\*")
EXPECTED_HYPOTHESES = ("H1", "H2", "H3", "H4", "H5")
EXPECTED_KINDS = ("Quantitative prediction", "Falsification")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _section_4(lines: list[str]) -> list[str]:
    """The lines of §4: from its heading to the next level-2 heading."""
    starts = [i for i, line in enumerate(lines) if line.rstrip() == SECTION_HEADING]
    assert len(starts) == 1, f"expected one {SECTION_HEADING!r} heading, found {len(starts)}"
    body = lines[starts[0] + 1 :]
    ends = [i for i, line in enumerate(body) if line.startswith("## ")]
    assert ends, "§4 has no following level-2 heading; cannot bound the section"
    return body[: ends[0]]


def _threshold_paragraphs(lines: list[str]) -> list[tuple[str, str, str]]:
    """(hypothesis, kind, paragraph text) for every threshold bullet in §4, in file order."""
    found: list[tuple[str, str, str]] = []
    hypothesis: str | None = None
    current: tuple[str, str, list[str]] | None = None

    def close() -> None:
        nonlocal current
        if current is not None:
            found.append((current[0], current[1], "\n".join(current[2])))
            current = None

    for line in _section_4(lines):
        heading = HYPOTHESIS_HEADING.match(line)
        bullet = THRESHOLD_BULLET.match(line)
        if heading:
            close()
            hypothesis = heading.group(1)
        elif bullet:
            close()
            assert hypothesis is not None, f"threshold bullet before any H heading: {line!r}"
            current = (hypothesis, bullet.group(1), [line])
        elif current is not None:
            continuation = line.strip() and line[0].isspace() and not line.lstrip().startswith(">")
            if continuation:
                current[2].append(line)
            else:
                close()
    close()
    return found


def test_thresholds_verbatim() -> None:
    source = RESEARCH_QUESTION.read_text(encoding="utf-8").splitlines()
    paragraphs = _threshold_paragraphs(source)

    # Guard against a vacuous pass: exactly one prediction and one falsification per hypothesis.
    shape = sorted((h, kind) for h, kind, _ in paragraphs)
    expected = sorted((h, kind) for h in EXPECTED_HYPOTHESES for kind in EXPECTED_KINDS)
    assert shape == expected, f"§4 parse found {shape}, expected {expected}"

    assert PREREG.is_file(), f"{PREREG.relative_to(REPO_ROOT)} does not exist"
    prereg = _normalize(PREREG.read_text(encoding="utf-8"))
    missing = [
        f"{h} {kind}: {_normalize(text)[:90]}..."
        for h, kind, text in paragraphs
        if _normalize(text) not in prereg
    ]
    assert not missing, "not verbatim in the prereg:\n" + "\n".join(missing)
