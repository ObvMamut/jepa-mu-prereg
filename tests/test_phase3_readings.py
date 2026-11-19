"""The frozen readings' guard (plan Task 25; rulings X0.2, X0.3; R17).

Every place where the frozen text admits two readings is implemented as its one recommended
reading, filed in ``analysis.frozen.READINGS`` and put in front of the user before any grid data
exist. Two things can silently drift away from that registry, and each test below catches one:

1. ``test_every_reading_id_in_owner_source``: a reading's ``owners`` are the modules that carry
   its ID in a comment at the implementing code (X0.2). A refactor that moves the code and drops
   the comment would leave a reading that nobody can find. RD-C1 is the one exemption: it is
   superseded by RD-D5 (X3, R17), has no implementation of its own and so no owner.
2. ``test_user_page_lists_every_reading_in_stakes_order``: the user review page
   (``docs/superpowers/phase3-user-review.md``) gives every reading a section, ordered by how much
   it can move (the ``Stakes`` literal's order: a verdict-flipping reading comes first), with the
   five things the user needs to decide (question, recommendation, why, the cost if wrong, the
   cost to change) and the filed text verbatim. The page is what the user confirms, and amendment
   1 files ``READINGS`` verbatim (X0.3), so a reading added to the registry, or a reading text
   amended in a fix round, without the page following would have the user confirm a different
   text from the one filed. Each section must also sit under the ``## … (stakes: X)`` heading of
   its own stakes class, so a reading cannot be filed under a lighter class than its own. Both
   tests iterate over ``READINGS`` itself: no count is hard-coded.

Page conventions the second test reads: a reading section is a ``### `` heading whose title
starts with ``RD-``; the reading IDs it covers are the ``RD-`` tokens of that heading, in order
(R17: RD-C1 and RD-D5 share one section); the section runs to the next heading of level 1 to 3.
Its stakes class is the ``(stakes: X)`` tag of the nearest ``## `` heading above it (none if that
heading has no tag). The verbatim text is compared after collapsing whitespace, so the page may
wrap it.
"""

import re
from pathlib import Path
from typing import get_args

from jepa_mu.analysis.frozen import READINGS, Stakes

REPO = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO / "src/jepa_mu"
PAGE = REPO / "docs/superpowers/phase3-user-review.md"

# An ID token that is not the prefix of a longer one ("RD-B1" must not match inside "RD-B10").
_ID = re.compile(r"RD-[A-Z]\d+(?!\d)")
_HEADING = re.compile(r"^(#{1,6}) (.*)$")
_STAKES_TAG = re.compile(r"\(stakes: ([a-z0-9]+)\)")
LABELS = (
    "**Question.**",
    "**Recommendation.**",
    "**Why.**",
    "**Cost if wrong.**",
    "**Cost to change.**",
)


def _squash(text: str) -> str:
    return " ".join(text.split())


def _reading_sections(page: str) -> list[tuple[list[str], str, str | None]]:
    """``[(ids, body, stakes)]`` for every ``### RD-…`` section of ``page``, in page order;
    ``stakes`` is the tag of the nearest ``## `` heading above the section."""
    lines = page.splitlines()
    starts = []  # (line index, level, title)
    for k, line in enumerate(lines):
        m = _HEADING.match(line)
        if m:
            starts.append((k, len(m.group(1)), m.group(2)))
    sections, stakes = [], None
    for n, (k, level, title) in enumerate(starts):
        if level == 2:
            tag = _STAKES_TAG.search(title)
            stakes = tag.group(1) if tag else None
        if level != 3 or not title.startswith("RD-"):
            continue
        end = next((j for j, lv, _ in starts[n + 1 :] if lv <= 3), len(lines))
        sections.append((_ID.findall(title), "\n".join(lines[k + 1 : end]), stakes))
    return sections


def test_every_reading_id_in_owner_source():
    """Each owner module of each reading contains the reading's ID (X0.2); RD-C1 is exempt and
    points to RD-D5 (R17), which is itself implemented."""
    assert READINGS["RD-C1"].superseded_by == "RD-D5"
    for rid, r in READINGS.items():
        if r.superseded_by is not None:
            assert r.owners == (), rid  # a superseded reading has no implementation of its own
            target = READINGS[r.superseded_by]
            assert target.superseded_by is None and target.owners, rid
            continue
        assert r.owners, rid
        for owner in r.owners:
            source = (PACKAGE_DIR / owner).read_text(encoding="utf-8")
            assert rid in _ID.findall(source), f"{rid} is not named in its owner {owner}"


def test_user_page_lists_every_reading_in_stakes_order():
    """The page has one section per reading (RD-C1 with RD-D5), ordered by the ``Stakes``
    literal's order and, within one stakes class, as ``READINGS`` orders them; each section sits
    under its own class's ``(stakes: X)`` heading and holds the five decision labels and the filed
    question and reading verbatim."""
    page = PAGE.read_text(encoding="utf-8")
    order = get_args(Stakes)
    assert order[:2] == ("verdict", "seed")  # the verdict-flipping readings lead
    expected = sorted(READINGS, key=lambda rid: order.index(READINGS[rid].stakes))
    sections = _reading_sections(page)
    listed = [rid for ids, _, _ in sections for rid in ids]
    assert listed == expected
    assert expected[:4] == ["RD-B1", "RD-B2", "RD-B3", "RD-B4"]
    for ids, body, stakes in sections:
        for label in LABELS:
            assert label in body, (ids, label)
        for rid in ids:
            r = READINGS[rid]
            assert stakes == r.stakes, (
                f"{rid} ({r.stakes}) sits under the (stakes: {stakes}) heading"
            )
            assert _squash(r.question) in _squash(body), f"{rid}: filed question not verbatim"
            assert _squash(r.reading) in _squash(body), f"{rid}: filed reading not verbatim"
    # Every ID also appears somewhere on the page outside its own heading (the short version).
    for rid in READINGS:
        assert len(re.findall(rf"{re.escape(rid)}(?!\d)", page)) >= 2, rid
