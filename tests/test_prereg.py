"""The pre-registration quotes its binding text verbatim (plan Task 15 Steps 1-2; 05 §4.2 item 4).

Three checks, each parsing the files at run time:

- `test_thresholds_verbatim`: every H1-H5 threshold paragraph (below);
- `test_glosses_verbatim`: the marked glosses, the user's and the executors' recorded
  readings of the binding text (see "Glosses" at the end);
- `test_predictions_inlined`: the filed predictions CSV, inlined in the prereg's §7.

Thresholds.

`research/question/research-question.md` §4 is the binding source of the thresholds. The
pre-registration (`prereg/preregistration.md`) is the frozen, timestamped copy a reviewer
reads. If the two ever disagree, the frozen copy no longer certifies the binding text. So this
test parses both files at run time and never holds the text itself: an edit to either side
fails it.

What counts as a paragraph. In RQ §4 and in the prereg's §5, each hypothesis
(`### H1 ...` to `### H5 ...`) is a list of top-level markdown bullets. The two that carry
thresholds start `- **Quantitative prediction.**` and `- **Falsification...**` (H4's reads
`- **Falsification (localizing, not global).**`). A paragraph is that bullet line plus its
indented continuation lines. It ends at a blank line, at the next top-level bullet, or at an
indented `>` gloss, because the glosses are commentary on the threshold, not the threshold.

Why the comparison is an equality of two maps. Both files are reduced to a map
{(hypothesis, kind) -> paragraph}, and the maps must be equal. A one-way "the source appears
somewhere in the prereg" check (round 0 of this test) passed when the binding text lost a
clause, when the prereg copy gained one, and when the real paragraph was hidden in an HTML
comment next to an altered visible copy. So:

- HTML comments are removed from both files before parsing: a comment is not rendered, so a
  threshold inside one is not a threshold anyone reads;
- each side must hold exactly one prediction and one falsification per hypothesis;
- each paragraph must equal its counterpart, not merely contain it.

What "verbatim" means here. Both sides are compared after collapsing every whitespace run to
one space, so re-wrapping a line or changing its indentation does not count as a change, and
every other character, including the bold label and the markdown emphasis, must match. The
prereg therefore copies each paragraph as a list item, not as a `>` blockquote.

One shape is refused outright. Inside a threshold bullet's list item, an indented line that is
not a `>` gloss after a blank line is a second paragraph of the same item: markdown renders it
as part of the threshold, but the paragraph rule above would silently drop it. The parser raises
instead, on either file, so the threshold can never extend past what is compared.

Glosses. A gloss is a blockquote whose first line opens `> **Gloss (` (possibly indented,
when it sits inside a list item) and which continues over every following line that starts with
`>` after its indentation, up to the next non-`>` line or the next gloss. It is compared with its
`>` markers removed and whitespace collapsed, so the prereg may de-indent a copy. Two directions
are checked, because each catches a different failure:

- every gloss of `research-question.md` must appear in the prereg, so a reading the user made
  on a threshold cannot be left out of the frozen copy;
- every gloss in the prereg must equal a gloss of a binding file (`research-question.md`,
  `experiment-design.md`, `decision-memo.md` or `research/constraints.md`), so a copy cannot
  drift from its source, be truncated, or be invented.

ED, DM and constraints glosses are copied selectively (only those a prereg section relies on),
so only the second direction applies to them.

Predictions. The CSV is compared byte for byte, not whitespace-normalized, because it is data:
§7 must hold exactly one fenced `csv` block, equal to `prereg/predictions-v1.csv`, and must state
that file's sha256.

Not here yet: `test_manifest_inlined` (the manifest's contents appear in the prereg) belongs to
plan Task 15 Step 3, when `prereg/MANIFEST-v1.sha256` first exists. It is deliberately absent
rather than skipped, so a missing check cannot hide behind a skip marker.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_QUESTION = REPO_ROOT / "research" / "question" / "research-question.md"
EXPERIMENT_DESIGN = REPO_ROOT / "research" / "question" / "experiment-design.md"
DECISION_MEMO = REPO_ROOT / "research" / "question" / "decision-memo.md"
CONSTRAINTS = REPO_ROOT / "research" / "constraints.md"
PREREG = REPO_ROOT / "prereg" / "preregistration.md"
PREDICTIONS = REPO_ROOT / "prereg" / "predictions-v1.csv"

RQ_SECTION = "## 4. Hypotheses"
PREREG_SECTION = "## 5. Thresholds, verbatim"
PREDICTIONS_SECTION = "## 7. Predictions"
GLOSS_START = re.compile(r"^\s*> \*\*Gloss \(")
CSV_FENCE = re.compile(r"^```csv\n(.*?)^```$", re.MULTILINE | re.DOTALL)
HYPOTHESIS_HEADING = re.compile(r"^### (H[1-5]) ")
THRESHOLD_BULLET = re.compile(r"^- \*\*(Quantitative prediction|Falsification)\b[^*]*\*\*")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
EXPECTED_KEYS = frozenset(
    (h, kind)
    for h in ("H1", "H2", "H3", "H4", "H5")
    for kind in ("Quantitative prediction", "Falsification")
)


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _section(text: str, heading: str, name: str) -> list[str]:
    """The lines of the level-2 section whose heading starts with `heading`, comments removed."""
    lines = HTML_COMMENT.sub("", text).splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(heading)]
    assert len(starts) == 1, f"{name}: expected one {heading!r} heading, found {len(starts)}"
    body = lines[starts[0] + 1 :]
    ends = [i for i, line in enumerate(body) if line.startswith("## ")]
    assert ends, f"{name}: no level-2 heading after {heading!r}; cannot bound the section"
    return body[: ends[0]]


def _threshold_paragraphs(lines: list[str], name: str) -> dict[tuple[str, str], str]:
    """{(hypothesis, kind): normalized paragraph} for every threshold bullet of a section."""
    found: dict[tuple[str, str], str] = {}
    hypothesis: str | None = None
    current: tuple[str, str, list[str]] | None = None
    in_item: tuple[str, str] | None = None  # the threshold bullet whose list item we are in

    def close() -> None:
        nonlocal current
        if current is not None:
            key = (current[0], current[1])
            assert key not in found, f"{name}: {key} appears twice"
            found[key] = _normalize("\n".join(current[2]))
            current = None

    for line in lines:
        heading = HYPOTHESIS_HEADING.match(line)
        bullet = THRESHOLD_BULLET.match(line)
        indented = bool(line.strip()) and line[0].isspace()
        gloss = line.lstrip().startswith(">")
        if heading or bullet or (line.strip() and not indented):
            close()
            in_item = None
        if heading:
            hypothesis = heading.group(1)
        elif bullet:
            assert hypothesis is not None, f"{name}: threshold bullet before any H heading"
            current = (hypothesis, bullet.group(1), [line])
            in_item = (hypothesis, bullet.group(1))
        elif current is not None and indented and not gloss:
            current[2].append(line)
        elif current is not None:
            close()  # a blank line or a gloss ends the paragraph, not the list item
        elif in_item is not None and indented and not gloss:
            raise AssertionError(
                f"{name}: {in_item} has an indented non-gloss line after its paragraph "
                f"ended; markdown renders it as part of the threshold: {line.strip()[:60]!r}"
            )
    close()
    return found


def test_thresholds_verbatim() -> None:
    source = _threshold_paragraphs(
        _section(RESEARCH_QUESTION.read_text(encoding="utf-8"), RQ_SECTION, "RQ §4"), "RQ §4"
    )
    assert set(source) == EXPECTED_KEYS, f"RQ §4 parse found {sorted(source)}"

    assert PREREG.is_file(), f"{PREREG} does not exist"
    copy = _threshold_paragraphs(
        _section(PREREG.read_text(encoding="utf-8"), PREREG_SECTION, "prereg §5"), "prereg §5"
    )
    assert set(copy) == EXPECTED_KEYS, f"prereg §5 parse found {sorted(copy)}"

    differ = [
        f"{h} {kind}:\n  RQ:     {source[(h, kind)]}\n  prereg: {copy[(h, kind)]}"
        for h, kind in sorted(EXPECTED_KEYS)
        if source[(h, kind)] != copy[(h, kind)]
    ]
    assert not differ, "prereg §5 differs from RQ §4:\n" + "\n".join(differ)


def _glosses(text: str) -> list[str]:
    """Every marked gloss of a file, `>` markers removed and normalized, comments removed."""
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in HTML_COMMENT.sub("", text).splitlines():
        if GLOSS_START.match(line):
            current = [line]
            blocks.append(current)
        elif current is not None and line.lstrip().startswith(">"):
            current.append(line)
        else:
            current = None
    return [_normalize(" ".join(line.lstrip()[1:] for line in block)) for block in blocks]


def test_glosses_verbatim() -> None:
    rq = _glosses(RESEARCH_QUESTION.read_text(encoding="utf-8"))
    assert rq, "research-question.md: no gloss found; the parser no longer sees its markers"
    binding = set(rq)
    for path in (EXPERIMENT_DESIGN, DECISION_MEMO, CONSTRAINTS):
        binding.update(_glosses(path.read_text(encoding="utf-8")))
    copies = _glosses(PREREG.read_text(encoding="utf-8"))

    left_out = [g[:100] for g in rq if g not in copies]
    assert not left_out, "RQ glosses missing from the prereg:\n" + "\n".join(left_out)
    unsourced = [g[:100] for g in copies if g not in binding]
    assert not unsourced, "prereg glosses that equal no binding-file gloss:\n" + "\n".join(
        unsourced
    )


def test_predictions_inlined() -> None:
    csv = PREDICTIONS.read_bytes()
    section = "\n".join(
        _section(PREREG.read_bytes().decode("utf-8"), PREDICTIONS_SECTION, "prereg §7")
    )
    blocks = CSV_FENCE.findall(section + "\n")
    assert len(blocks) == 1, f"prereg §7: expected one ```csv block, found {len(blocks)}"
    assert blocks[0] == csv.decode("utf-8"), "prereg §7's CSV differs from predictions-v1.csv"
    digest = hashlib.sha256(csv).hexdigest()
    assert f"{digest}  prereg/predictions-v1.csv" in section, (
        f"prereg §7 does not state the CSV's sha256 {digest}"
    )
