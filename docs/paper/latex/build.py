#!/usr/bin/env python3
"""Convert the paper's markdown drafts into LaTeX section files for main.tex.

Run from the repository (or worktree) root:

    CUDA_VISIBLE_DEVICES= uv run --frozen --offline --no-sync python -I -B \
        docs/paper/latex/build.py [--branch all|B0..B9|B1,B5]

Standard library only. Pandoc does the markdown -> LaTeX conversion; this script does
the project-specific work around it, which pandoc cannot know about:

1. keep only paper text: each draft opens with front matter (an H1 "Draft -- ..." title
   and status/source notes) and may end with notes for the reader ("Why ..."), a
   placeholder index or a positioning summary. Those are dropped.
2. resolve the outcome-branch alternatives (<!-- B1 -->, <!-- B3-B7 -->, ...):
   typeset all of them in labelled boxes (--branch all), or keep one branch's text.
3. map the citation forms [arXiv:ID, `key`] and [arXiv:ID] to \\citep{key}, looking
   keys up in docs/paper/references.bib (else research/literature/bibliography.bib).
4. render the placeholders [[TBD: ...]], {{field}} and [TBD-...] as a red \\tbd{...}.
5. typeset each mermaid diagram from its vector render in diagrams/ (render_diagrams.py
   draws them with mermaid-cli), but only when diagrams/index.json lists the sha256 of that
   exact block source; an edited or unrendered diagram falls back to a placeholder box and
   a build-report warning. A "### Figure F1: ..." heading above a diagram makes it a
   numbered figure, captioned by the "*Figure F1.*" paragraph below it.
6. strip the hand-written heading numbers (LaTeX numbers sections itself) and check
   that LaTeX's numbering will agree with the numbers the drafts' prose refers to.
7. move appendix material that a draft keeps in its body to the appendix: Methods
   §4.7-§4.8 are typeset as Appendix A.9-A.10, after the pre-registration appendix, and
   every prose reference to them ("§4.7.3", "Methods §4.7.6") is renumbered to match.
   The filled results (results.md) are §5 up to their "## Appendix C" heading, and
   Appendix C from it on.
8. read the caption draft from each figure snippet's header (docs/paper/latex/figures/,
   written by tools/figures.py) into build/figcaptions.tex, which main.tex's \\figstub
   prints as the figure's caption.

Everything it writes goes to docs/paper/latex/build/ (gitignored). It never edits a
draft. Missing drafts get a stub section, so main.tex always compiles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # docs/paper/latex -> repository root
DRAFTS = ROOT / "docs" / "paper" / "drafts"
BUILD = HERE / "build"
FIGURES = HERE / "figures"  # main.tex's \jepafigdir: the figure pipeline's snippets
DIAGRAMS = HERE / "diagrams"  # the mermaid renders (render_diagrams.py)
DIAGRAM_INDEX = DIAGRAMS / "index.json"  # render file -> sha256 of its block source
PAPER_BIB = ROOT / "docs" / "paper" / "references.bib"
RESEARCH_BIB = ROOT / "research" / "literature" / "bibliography.bib"

BRANCHES = [f"B{i}" for i in range(0, 10)]  # branch map v2: B0-B9
# The title is T1 under every outcome (the investigator's ruling 1 of 2026-11-30,
# docs/paper/pre-result-rulings-2026-11-30.md); outline §1's other options are retired.
TITLES = ["T1"]


@dataclass(frozen=True)
class Draft:
    """One draft and where it sits in the paper.

    `first` is the number (or appendix letter) LaTeX will give the draft's first
    section; build.py uses it only to check that the drafts' own numbers agree.
    `title` is used for a stub when the draft is missing, and for the \\section that
    build.py emits when a draft's ## headings are subsections (threats, appendices A, D).

    A part of a draft: `source` names the draft file when it is not `name`, and `upto`
    / `after` (a heading regex) keep only the text before / from that heading on. A
    "continuation" part emits no \\section: its headings continue the subsections of
    the section `first` names, which the draft before it in PAPER opened.
    """

    name: str
    title: str
    first: str
    kind: str = "section"  # "abstract" | "section" | "continuation"
    source: str = ""  # the draft file's basename, when it differs from `name`
    upto: str = ""
    after: str = ""

    @property
    def file(self) -> str:
        return self.source or self.name


# Methods §4.7 (provenance, freeze and deviations) and §4.8 (anchors) are appendix
# material by the draft's own headings. They are typeset as the last subsections of
# Appendix A, the pre-registration appendix they document; §4 ends at §4.6.
METHODS_APPENDIX = r"^###\s+4\.7\s"
# The filled results (results.md) end with the template's §8 outputs under the heading
# "## Appendix C: ...". §5 is the part before that heading and Appendix C the part from it
# on. The §5 part keeps the name "results-template" because main.tex inputs
# build/results-template.tex.
RESULTS_APPENDIX = r"^##\s+Appendix C\b"

PAPER = [
    Draft("abstract", "Abstract", "", kind="abstract"),
    Draft("introduction", "Introduction", "1"),
    Draft("related-work", "Related work", "2"),
    Draft("methods", "Background and pre-registered design", "3", upto=METHODS_APPENDIX),
    Draft("results-template", "Results", "5", source="results", upto=RESULTS_APPENDIX),
    Draft("discussion", "Discussion", "6"),
    Draft("threats-to-validity", "Threats to validity", "7"),
    Draft("conclusion", "Conclusion", "8"),
    Draft("appendix-preregistration", "The pre-registration", "A"),
    Draft("methods-appendix", "The pre-registration", "A", kind="continuation",
          source="methods", after=METHODS_APPENDIX),
    Draft("appendix-benefit", "Per-cell benefit", "B"),
    Draft("results-appendix", "Secondary, exploratory and context outputs", "C",
          source="results", after=RESULTS_APPENDIX),
    Draft("appendix-reproducibility", "Compute, environment, determinism and incidents", "D"),
]

# A ## (or deeper) heading whose title matches is a note for the investigator, not
# paper text: the section is dropped up to the next heading of the same or higher level.
NOT_PAPER_ANY_LEVEL = re.compile(
    r"not paper text|not for the paper|note for the reader|notes? to self|drafting notes?",
    re.I,
)
NOT_PAPER_LEVEL2 = re.compile(
    r"^(why\b|placeholder index|positioning summary|changelog|change log|open questions"
    r"|review notes?|todo\b)",
    re.I,
)
NOTE_FIRST_LINE = re.compile(r"^\*?_?a note for the reader.*not (for )?the paper", re.I)

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# "1. Introduction", "2.1 The JEPA lineage", "D.1.1 The machine", "§7 Threats", "7.0 Overview"
HEADING_NUMBER = re.compile(r"^(?:§\s*)?((?:[A-Z]|\d+)(?:\.\d+)+|\d+|[A-Z](?=\.\s))\.?\s+(.*)$")
# "Appendix C: Secondary, ..." (results.md's appendix part): the number is the letter.
APPENDIX_HEADING = re.compile(r"^Appendix\s+([A-Z]):\s+(.*)$")


def split_heading_number(title: str) -> tuple[str | None, str]:
    """'2.1 The X' -> ('2.1', 'The X'); 'Appendix C: The X' -> ('C', 'The X')."""
    m = APPENDIX_HEADING.match(title) or HEADING_NUMBER.match(title)
    return (m.group(1), m.group(2)) if m else (None, title)


FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")

# Branch markers. A spec is "B1", "B3–B7", "B1, B5", "B1/B2" (any of them), "B2 + U1"
# (all of them), or "UNCOVERED: U1" (a verdict combination no pre-registered branch
# covers), followed by an optional note ("only: ...", "splice sentence (...)",
# ", add only if H3 passed ...").
# Branch map v2 (B0-B9) uses alternatives and conditional notes only; the splice and
# UNCOVERED forms are still parsed, for older drafts, but the current drafts use neither.
BRANCH_ID = r"[BU]\d"
BRANCH_SPEC = re.compile(
    r"^\s*(?P<unc>UNCOVERED\s*:\s*)?"
    rf"(?P<expr>{BRANCH_ID}(?:\s*(?:[–—-]|to)\s*[BU]?\d)?"
    rf"(?:\s*(?:,|/|\+|&|and|or)\s*{BRANCH_ID}(?:\s*(?:[–—-]|to)\s*[BU]?\d)?)*)"
    r"(?P<rest>.*)$",
    re.S,
)
MARKER_LINE = re.compile(r"^\s*<!--\s*(?P<spec>(?:UNCOVERED\s*:\s*)?[BU]\d.*?)\s*-->\s*$")
CLOSE_LINE = re.compile(r"^\s*<!--\s*(?:/|end\s+)\s*(?:[BU]\d.*?|branch(?:es)?)\s*-->\s*$", re.I)
INLINE_MARKER = re.compile(r"<!--\s*(?P<spec>B\d.*?)\s*-->|⟨(?P<spec2>B\d[^⟩]*)⟩")

# Citations: [arXiv:ID, `key`], [arXiv:ID], [arXiv:ID†], and ";"-separated lists of them.
CITE_ONE = re.compile(
    r"arXiv:\s*(?P<id>\d{4}\.\d{4,5})(?:v\d+)?\s*(?P<dagger>†)?"
    r"(?:\s*,\s*`(?P<key>[A-Za-z][\w:.+-]*)`|\s*,\s*(?P<key2>[a-z][a-z0-9]*\d{4}[a-z0-9]*))?"
    r"(?:\s*,\s*(?P<loc>[^;`]+?))?"  # a locator: "Appendix B.3", "Table 7"
)
CITE_GROUP = re.compile(r"\[(?P<body>\s*arXiv:[^\[\]]*?)\]", re.S)
BARE_ARXIV = re.compile(r"arXiv:\s*\d{4}\.\d{4,5}")

# Placeholders.
PH_DOUBLE = re.compile(r"\[\[\s*(?P<body>TBD\b[^\[\]]*?)\s*\]\]", re.S)
PH_TBD_DASH = re.compile(r"\[(?P<body>TBD-[A-Z0-9][^\[\]]*?)\]", re.S)
PH_CURLY = re.compile(r"\{\{\s*(?P<body>[^\s{}][^{}]{0,160}?)\s*\}\}")

# Editorial flags left in the text for the user, such as <!-- USER DECISION: ... --> and
# <!-- LEDGER NOTE: ... -->. pandoc would drop HTML comments silently; these are open
# decisions, so the draft PDF shows them as orange notes.
EDIT_NOTE = re.compile(r"<!--\s*(?P<tag>[A-Z][A-Z ]{2,}[A-Z])\s*:\s*(?P<body>.*?)\s*-->", re.S)
EDIT_NOTE_SKIP = {"UNCOVERED", "ALL BRANCHES"}

TABLE_CAPTION = re.compile(r"^\*\*Table\s+(?P<num>[A-Z]?\d+)[.:]\s*(?P<rest>.*)$", re.S)


# --------------------------------------------------------------------------- report


@dataclass
class Report:
    warnings: list[str] = field(default_factory=list)
    unmapped: dict[str, list[str]] = field(default_factory=dict)  # id -> drafts
    remapped: list[str] = field(default_factory=list)
    notes: dict[str, list[str]] = field(default_factory=dict)  # draft -> notes
    tables: int = 0  # numbered table captions so far, in paper order (normalise_tables)

    def warn(self, draft: str, msg: str) -> None:
        line = f"[{draft}] {msg}"
        self.warnings.append(line)
        print(f"warning: {line}", file=sys.stderr)

    def note(self, draft: str, msg: str) -> None:
        self.notes.setdefault(draft, []).append(msg)


# --------------------------------------------------------------------------- helpers


def latex_escape(text: str) -> str:
    """Escape LaTeX specials in plain text. Non-ASCII is left for unicode.tex."""
    out = []
    for ch in text:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "{}$&#_%":
            out.append("\\" + ch)
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        else:
            out.append(ch)
    return "".join(out)


def raw_inline(latex: str) -> str:
    """A pandoc raw-LaTeX inline: `...`{=latex}, with a fence longer than any run inside."""
    longest = max((len(m) for m in re.findall(r"`+", latex)), default=0)
    tick = "`" * (longest + 1)
    pad = " " if latex.startswith("`") or latex.endswith("`") else ""
    return f"{tick}{pad}{latex}{pad}{tick}{{=latex}}"


def raw_block(latex: str) -> str:
    return f"\n```{{=latex}}\n{latex}\n```\n"


def squash(text: str) -> str:
    """Join a placeholder or citation that the draft wrapped over lines (and '>' quotes)."""
    return re.sub(r"\s*\n[ \t]*(?:>[ \t]*)*", " ", text).strip()


@dataclass
class Marker:
    ids: set[str]
    conj: bool  # "B2 + U1": every id must be selected
    kind: str  # "alt" | "splice" | "conditional" | "uncovered"
    label: str
    note: str


def parse_branch_set(spec: str) -> tuple[set[str], str, str] | None:
    """'B3–B7' -> ({B3..B7}, 'B3–B7', rest). None if the spec is not a branch marker."""
    m = parse_marker(spec)
    return (m.ids, m.label, m.note) if m else None


def parse_marker(spec: str) -> Marker | None:
    m = BRANCH_SPEC.match(spec)
    if not m:
        return None
    expr, rest = m.group("expr"), m.group("rest").strip()
    chosen: set[str] = set()
    for part in re.split(r"\s*(?:,|/|\+|&|\band\b|\bor\b)\s*", expr):
        r = re.match(r"([BU])(\d)(?:\s*(?:[–—-]|to)\s*[BU]?(\d))?", part.strip())
        if not r:
            continue
        lo = int(r.group(2))
        hi = int(r.group(3)) if r.group(3) else lo
        chosen.update(f"{r.group(1)}{i}" for i in range(lo, hi + 1))
    label = re.sub(r"\s+", " ", expr.strip())
    note = re.sub(r"^[\s,:;—–-]+", "", rest)
    conj = "+" in expr
    if m.group("unc"):
        kind = "uncovered"
    elif re.match(r"(?:add\s+)?(?:only\s+)?if\b", note, re.I):
        kind = "conditional"  # "B1, if H3 passed", "B1, add only if H3 passed (...)"
    elif re.match(r"(?:\(\s*a\s+)?splice\b", note, re.I):
        kind = "splice"  # "B5 splice sentence (B5 beside another branch)"
    else:
        kind = "alt"
    if re.match(r"only\b", rest, re.I):
        label += " only"
    return Marker(chosen, conj, kind, label, note)


def marker_title(mk: Marker) -> str:
    """The label printed on an alternative's box in --branch all."""
    if mk.kind == "uncovered":
        head = f"{mk.label}: a verdict combination no pre-registered branch covers"
    elif mk.kind == "splice":
        head = f"{mk.label} splice sentence"
    elif len(mk.ids) > 1 and not mk.conj:
        head = f"Branches {mk.label}"
    else:
        head = f"Branch {mk.label}"
    note = re.sub(r"^(only|splice sentence)\b[\s:;,]*", "", mk.note, flags=re.I).strip()
    if note and mk.kind in ("conditional", "splice", "uncovered"):
        head += f" --- {note}"
    elif note and mk.label.endswith(" only"):
        head += f" --- {note}"
    return head


# ---------------------------------------------------------------------- bibliography


def parse_bib(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return (key -> eprint, eprint -> key) from a .bib file (eprint may be '')."""
    text = path.read_text(encoding="utf-8")
    key_to_id: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", text, re.S):
        key, body = m.group(1), m.group(2)
        e = re.search(r"\beprint\s*=\s*[{\"]\s*([^}\"]+?)\s*[}\"]", body, re.I)
        eid = re.sub(r"v\d+$", "", e.group(1)) if e else ""
        key_to_id[key] = eid
        if eid and eid not in id_to_key:
            id_to_key[eid] = key
    return key_to_id, id_to_key


def prepare_bib(report: Report) -> tuple[dict[str, str], dict[str, str], str]:
    """Copy the bibliography into build/references.bib and return its lookup tables."""
    if PAPER_BIB.exists():
        src = PAPER_BIB
        text = src.read_text(encoding="utf-8")
    else:
        src = RESEARCH_BIB
        text = src.read_text(encoding="utf-8")
        # The research bib has unescaped "_" in a title (Torch.manual_seed), which is a
        # LaTeX error in the typeset reference list. Escape it in the copy only.
        def fix_title(m: re.Match[str]) -> str:
            return re.sub(r"(?<!\\)_", r"\\_", m.group(0))

        text = re.sub(r"(?im)^\s*title\s*=.*$", fix_title, text)
        report.warn("bib", "docs/paper/references.bib not found; using a copy of "
                    "research/literature/bibliography.bib")
    (BUILD / "references.bib").write_text(text, encoding="utf-8")
    k2i, i2k = parse_bib(BUILD / "references.bib")
    return k2i, i2k, str(src.relative_to(ROOT))


# ------------------------------------------------------------------ paper-text filter


def split_lines_outside_fences(lines: list[str]) -> list[bool]:
    """For each line, True if it is inside (or is the fence of) a fenced code block."""
    inside = []
    fence: str | None = None
    for line in lines:
        m = FENCE.match(line)
        if fence is None:
            if m:
                fence = m.group(2)[0] * len(m.group(2))
                inside.append(True)
            else:
                inside.append(False)
        else:
            inside.append(True)
            if m and m.group(2).startswith(fence) and not m.group(3).strip():
                fence = None
    return inside


def keep_paper_text(name: str, text: str, report: Report) -> tuple[list[str], str | None, int]:
    """Drop front matter, reader notes and non-paper sections. Returns (lines, H1, offset)."""
    lines = text.split("\n")
    in_code = split_lines_outside_fences(lines)
    h1 = None
    for line, code in zip(lines, in_code):
        if not code and line.startswith("# "):
            h1 = line[2:].strip()
            break

    # Front matter: everything before the first ## heading (the H1 title and the
    # status / sources / provenance notes). Fallback: up to the first thematic break.
    start = next(
        (i for i, (ln, c) in enumerate(zip(lines, in_code)) if not c and ln.startswith("## ")),
        None,
    )
    if start is None:
        start = next(
            (i + 1 for i, (ln, c) in enumerate(zip(lines, in_code))
             if not c and ln.strip() == "---"),
            None,
        )
        if start is None:
            start = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("# ")), 0)
        report.note(name, "no ## heading: front matter taken to end at the first '---' "
                          "(or the H1 line)")
    dropped_front = start
    body = lines[start:]
    code = in_code[start:]

    # Non-paper sections.
    keep: list[str] = []
    skip_level: int | None = None
    for i, (line, c) in enumerate(zip(body, code)):
        m = None if c else HEADING.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2)
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None:
                plain = HEADING_NUMBER.sub(r"\2", title)
                nxt = next((b for b in body[i + 1:] if b.strip()), "")
                if (NOT_PAPER_ANY_LEVEL.search(title)
                        or (level == 2 and NOT_PAPER_LEVEL2.match(plain))
                        or NOTE_FIRST_LINE.match(nxt.strip())):
                    skip_level = level
                    report.note(name, f"dropped non-paper section: {'#' * level} {title}")
                    continue
        if skip_level is None:
            keep.append(line)

    # Thematic breaks separate the drafts' sections; in the paper they would print as
    # stray rules. Drop a bare '---' that follows a blank line (a setext underline
    # follows text, so it is left alone).
    out: list[str] = []
    code2 = split_lines_outside_fences(keep)
    for i, (line, c) in enumerate(zip(keep, code2)):
        if not c and line.strip() in ("---", "***", "___") and (i == 0 or not keep[i - 1].strip()):
            continue
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return out, h1, dropped_front


def take_part(draft: Draft, lines: list[str], report: Report | None) -> tuple[list[str], int]:
    """The part of a draft's paper text that `draft.upto` / `draft.after` select.

    Returns (lines, index of the first kept line). The split heading must exist: a
    renamed heading would otherwise silently put the appendix back into the body."""
    pattern = draft.upto or draft.after
    if not pattern:
        return lines, 0
    in_code = split_lines_outside_fences(lines)
    cut = next((i for i, (ln, c) in enumerate(zip(lines, in_code))
                if not c and re.match(pattern, ln)), None)
    if cut is None:
        raise SystemExit(f"{draft.name}: no heading in {draft.file}.md matches /{pattern}/; "
                         "update its split pattern in build.py's PAPER table")
    if report is not None:
        where = "before" if draft.upto else "from"
        report.note(draft.name, f"kept the part of {draft.file}.md {where} the heading "
                                f"'{lines[cut].strip()}'")
    if draft.upto:
        kept = lines[:cut]
        while kept and (not kept[-1].strip() or kept[-1].strip() == "---"):
            kept.pop()
        return kept, 0
    return lines[cut:], cut


def continuation_map(report: Report) -> tuple[dict[str, str], dict[str, int]]:
    """Old subsection numbers of each continuation part -> their appendix numbers, and
    for each continuation part, how many subsections its section already has.

    Methods' '### 4.7' and '### 4.8' follow the last '## A.n' of appendix A, so they
    become A.(n+1) and A.(n+2). Computed from the drafts, so a new A.n subsection
    renumbers them without an edit here."""
    mapping: dict[str, str] = {}
    starts: dict[str, int] = {}
    for k, d in enumerate(PAPER):
        if d.kind != "continuation":
            continue
        host = next((p for p in reversed(PAPER[:k]) if p.first == d.first), None)
        if host is None or not (DRAFTS / f"{host.file}.md").exists():
            report.warn(d.name, f"no draft opens section {d.first}; "
                                "its headings keep their numbers")
            continue
        scratch = Report()
        host_lines, _, _ = keep_paper_text(host.name, (DRAFTS / f"{host.file}.md").read_text(
            encoding="utf-8"), scratch)
        n = sum(1 for ln in host_lines
                if (m := HEADING.match(ln)) and len(m.group(1)) == 2
                and (split_heading_number(m.group(2))[0] or "").startswith(f"{d.first}."))
        part, _ = take_part(d, keep_paper_text(d.name, (DRAFTS / f"{d.file}.md").read_text(
            encoding="utf-8"), scratch)[0], None)
        olds = [num for ln in part
                if (m := HEADING.match(ln)) and len(m.group(1)) == 3
                and (num := split_heading_number(m.group(2))[0])]
        for i, old in enumerate(olds):
            mapping[old] = f"{d.first}.{n + i + 1}"
        starts[d.name] = n
        report.note(d.name, "renumbered: " + ", ".join(f"§{o} -> §{mapping[o]}" for o in olds))
    return mapping, starts


def renumber_refs(name: str, lines: list[str], mapping: dict[str, str], report: Report,
                  headings: bool = False) -> list[str]:
    """Rewrite prose references to moved subsections ("Methods §4.7.6" -> "Appendix A.9.6",
    "§4.7.3" -> "§A.9.3"), and with `headings`, the moved headings' own numbers.

    A bare "§4.7" right after another document's name ("05 §4.7", "prereg §4.7",
    "`02-training.md` §4.7") is that document's section, not the paper's: it is left alone."""
    if not mapping:
        return lines
    keys = "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
    methods_ref = re.compile(rf"Methods\s+§\s*({keys})(?!\d)((?:\.\d+)*)")
    bare_ref = re.compile(rf"§\s*({keys})(?!\d)((?:\.\d+)*)")
    head = re.compile(rf"^(#{{3,6}}\s+)({keys})(?!\d)((?:\.\d+)*)(\s)")
    other_doc = re.compile(r"(?:\b(?:\d\d|pr|prereg|am1|ED|RQ|outline|amendment)|\.md`?)\s*$")
    in_code = split_lines_outside_fences(lines)
    out, n = [], 0
    for line, c in zip(lines, in_code):
        if not c:
            line, k1 = methods_ref.subn(
                lambda m: f"Appendix {mapping[m.group(1)]}{m.group(2)}", line)
            k2 = 0

            def bare(m: re.Match[str]) -> str:
                nonlocal k2
                if other_doc.search(m.string[:m.start()]):
                    return m.group(0)
                k2 += 1
                return f"§{mapping[m.group(1)]}{m.group(2)}"

            line = bare_ref.sub(bare, line)
            n += k1 + k2
            if headings:
                line = head.sub(
                    lambda m: f"{m.group(1)}{mapping[m.group(2)]}{m.group(3)}{m.group(4)}", line)
        out.append(line)
    if n:
        report.note(name, f"{n} prose reference(s) to a moved subsection renumbered "
                          f"({', '.join(f'§{o} -> §{v}' for o, v in mapping.items())})")
    return out


# ----------------------------------------------------------------------- mermaid


# A "### Figure F1: Title" heading right above a diagram makes it a numbered figure (the
# float \label{fig:F1}), and the paragraph right below the diagram that opens with
# "*Figure F1.*" is its caption. Any other diagram is inline and unnumbered.
FIGURE_HEADING = re.compile(r"^Figure\s+(?P<id>F\d+[a-z]?)\s*[:.]\s*(?P<title>.+)$")
FIGURE_CAPTION = re.compile(r"^\*Figure\s+(?P<id>F\d+[a-z]?)[.:]\*\s*(?P<text>.*)$", re.S)


def mermaid_blocks(lines: list[str]) -> list[tuple[int, int, list[str]]]:
    """Each mermaid block: (index of its opening fence, index of its closing fence, body)."""
    blocks = []
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m and m.group(3).strip().lower().startswith("mermaid"):
            fence = m.group(2)
            j = i + 1
            while j < len(lines) and not (lines[j].strip().startswith(fence)
                                          and not lines[j].strip()[len(fence):].strip()):
                j += 1
            blocks.append((i, j, lines[i + 1:j]))
            i = j + 1
            continue
        i += 1
    return blocks


def mermaid_hash(src: list[str]) -> str:
    """The sha256 that diagrams/index.json keys a render by: the block's body, the lines
    between its fences joined by newlines, as replace_mermaid sees it."""
    return hashlib.sha256("\n".join(src).encode("utf-8")).hexdigest()


def source_line(file: str, src: list[str]) -> int:
    """The line of docs/paper/drafts/<file>.md that opens the mermaid block `src`, or 0.

    The paper-text filters drop lines (front matter, thematic breaks), so an index into the
    filtered text is not a line of the draft; the block is found in the draft instead."""
    raw = (DRAFTS / f"{file}.md").read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    for k, line in enumerate(raw):
        m = FENCE.match(line)
        if m and m.group(3).strip().lower().startswith("mermaid") \
                and raw[k + 1:k + 1 + len(src)] == src:
            return k + 1
    return 0


def load_diagram_index(report: Report) -> dict[str, str]:
    """diagrams/index.json as {sha256 of a block's source: its render's file name}."""
    if not DIAGRAM_INDEX.exists():
        report.warn("diagrams", f"{DIAGRAM_INDEX.relative_to(ROOT)} not found: every mermaid "
                                "diagram is a placeholder box")
        return {}
    index = json.loads(DIAGRAM_INDEX.read_text(encoding="utf-8"))
    return {entry["sha256"]: pdf for pdf, entry in index["diagrams"].items()}


def replace_mermaid(draft: Draft, lines: list[str], report: Report, line0: int,
                    renders: dict[str, str]) -> list[str]:
    """Typeset each mermaid block from its render in diagrams/, else as a placeholder box.

    A render is used only when diagrams/index.json lists the sha256 of this very block and
    its PDF exists. A diagram edited since it was rendered therefore never prints its old
    drawing: it falls back to the placeholder box, and the build report warns with the
    draft line to re-render (README.md, "Diagrams")."""
    name = draft.name
    out: list[str] = []
    pos = 0
    for i, j, src in mermaid_blocks(lines):
        out.extend(lines[pos:i])
        pos = j + 1
        kind = next((s.strip().split()[0] for s in src if s.strip()), "diagram")
        title = next((s.split(":", 1)[1].strip() for s in src
                      if s.strip().startswith("accTitle:")), "")
        descr = next((s.split(":", 1)[1].strip() for s in src
                      if s.strip().startswith("accDescr:")), "")
        where = f"{draft.file}.md line {source_line(draft.file, src) or line0 + i + 1}"
        # A "### Figure F1: Title" heading right above the diagram names it; fold it in
        # rather than leave a subsection called "Figure F1" in the paper.
        k = len(out) - 1
        while k >= 0 and not out[k].strip():
            k -= 1
        fig = None
        if k >= 0 and (h := HEADING.match(out[k])) and (fig := FIGURE_HEADING.match(h.group(2))):
            del out[k:]
            report.note(name, f"heading '{h.group(2)}' folded into its diagram")
        label = (fig.group("title") if fig else title) or title or "untitled diagram"
        render = renders.get(mermaid_hash(src))
        if render is None or not (DIAGRAMS / render).exists():
            why = ("diagrams/index.json has no render of this source (edited since it was "
                   "rendered, or never rendered)" if render is None
                   else f"diagrams/{render} is listed but missing")
            report.warn(name, f"mermaid {kind} '{label}' at {where}: {why}; typeset as a "
                              "placeholder box. Re-render it: README.md, 'Diagrams'")
            head = f"Figure {fig.group('id')}: {label}" if fig else label
            body = (f"Mermaid \\texttt{{{latex_escape(kind)}}} diagram with no current render "
                    f"(source: \\texttt{{{latex_escape(where)}}}).")
            if descr:
                body += f" \\emph{{Description:}} {latex_escape(descr)}"
            out.append(raw_block(f"\\begin{{diagramstub}}{{{latex_escape(head)}}}\n{body}\n"
                                 f"\\end{{diagramstub}}"))
            continue
        graphic = f"\\jepadiagramgraphic{{{(DIAGRAMS / render).relative_to(HERE).as_posix()}}}"
        if fig is None:
            out.append(raw_block(f"\\jepadiagram{{{latex_escape(label)}}}{{{graphic}}}"))
            report.note(name, f"mermaid {kind} at {where} -> inline diagram {render}")
            continue
        # A numbered figure: its caption is the "*Figure F1.*" paragraph below the diagram.
        fid = fig.group("id")
        k = pos
        while k < len(lines) and not lines[k].strip():
            k += 1
        end = k
        while end < len(lines) and lines[end].strip():
            end += 1
        cap = FIGURE_CAPTION.match("\n".join(lines[k:end]))
        caption = latex_escape(label) + "."
        if cap and cap.group("id") == fid:
            pos = end
            caption += " " + run_pandoc(f"{name} (Figure {fid} caption)", cap.group("text"),
                                        0, report).strip()
        else:
            report.warn(name, f"Figure {fid} at {where} has no '*Figure {fid}.*' caption "
                              "paragraph right below it; its caption is its title only")
        out.append(raw_block(
            f"\\begin{{figure}}[tbp]\n\\centering\\jepafigid{{{fid}}}%\n{graphic}\n"
            f"\\caption[{latex_escape(label)}]{{{caption}}}\n\\label{{fig:{fid}}}\n"
            f"\\end{{figure}}"))
        report.note(name, f"mermaid {kind} at {where} -> Figure {fid} ({render}), a float "
                          "with its caption paragraph")
    out.extend(lines[pos:])
    return out


# ---------------------------------------------------------------------- branches


def selected(chosen: set[str], branch: set[str] | None) -> bool:
    return branch is None or bool(chosen & branch)


def process_inline_markers(text: str, branch: set[str] | None, name: str,
                           report: Report) -> str:
    """Within one block, split at inline markers (<!-- B3 --> text...) and select/tag."""
    parts = INLINE_MARKER.split(text)
    # re.split with two groups yields: pre, spec, spec2, seg, spec, spec2, seg, ...
    out = [parts[0]]
    for k in range(1, len(parts), 3):
        spec = parts[k] or parts[k + 1] or ""
        seg = parts[k + 2]
        parsed = parse_branch_set(spec)
        if parsed is None:
            out.append(seg)
            continue
        chosen, label, _ = parsed
        if branch is None:
            out.append(raw_inline(f"\\branchtag{{{latex_escape(label)}}}") + " " + seg.lstrip())
        elif selected(chosen, branch):
            out.append(seg)
        else:
            # Keep any trailing newline structure but drop the sentence.
            out.append("\n" if seg.endswith("\n") else "")
    return "".join(out)


LIST_ITEM_MARKER = re.compile(
    r"^(?P<lead>\s*(?:[-*+]|\d+[.)])\s+)<!--\s*(?P<spec>[BU]\d.*?)\s*-->\s*(?P<text>.*)$")


def mark_list_items(name: str, lines: list[str], branch: set[str] | None,
                    report: Report) -> list[str]:
    """'- <!-- B3 --> text' (discussion §6.5): a list item that belongs to one branch.
    Tag it (all), or keep / drop the whole item with its continuation lines."""
    out: list[str] = []
    i = 0
    n = 0
    while i < len(lines):
        m = LIST_ITEM_MARKER.match(lines[i])
        mk = parse_marker(m.group("spec")) if m else None
        if not mk:
            out.append(lines[i])
            i += 1
            continue
        n += 1
        j = i + 1
        indent = len(m.group("lead"))
        while j < len(lines) and lines[j].strip() and \
                len(lines[j]) - len(lines[j].lstrip()) >= min(indent, 2) and \
                not LIST_ITEM_MARKER.match(lines[j]) and \
                not re.match(r"^\s*(?:[-*+]|\d+[.)])\s", lines[j]):
            j += 1
        if branch is None:
            tag = raw_inline(f"\\branchtag{{{latex_escape(mk.label)}}}")
            out.append(f"{m.group('lead')}{tag} {m.group('text')}")
            out.extend(lines[i + 1:j])
        elif (mk.ids <= branch) if mk.conj else bool(mk.ids & branch):
            out.append(f"{m.group('lead')}{m.group('text')}")
            out.extend(lines[i + 1:j])
        i = j
    if n:
        report.note(name, f"{n} list item(s) carry a branch marker")
    return out


def resolve_branches(name: str, lines: list[str], branch: set[str] | None,
                     report: Report, nested: bool = False) -> list[str]:
    """Find every marker-line alternative, then typeset all (boxed) or select some.

    Selection rules (--branch Bk or a comma list for co-occurring branches):
    - an ordinary alternative is kept if any of its ids is selected ("B2 + U1": all);
    - a splice sentence sits beside another branch by definition, so it is kept only
      when all its ids are selected and more than one branch is selected; it then
      replaces the standalone block of the branch it splices in;
    - a conditional alternative ("add only if H3 passed") depends on an outcome the
      branch does not determine, so it is kept in its labelled box;
    - an uncovered combination (U1...) is kept only if selected by name.
    """
    in_code = split_lines_outside_fences(lines)
    items: list[tuple[str, object]] = []  # ("line", str) | ("alt", (Marker, text))
    extent3 = empty = 0
    lines = mark_list_items(name, lines, branch, report)
    in_code = split_lines_outside_fences(lines)
    i = 0
    while i < len(lines):
        line = lines[i]
        m = None if in_code[i] else MARKER_LINE.match(line)
        mk = parse_marker(m.group("spec")) if m else None
        if not mk:
            items.append(("line", line))
            i += 1
            continue
        j = i + 1
        # Extent 1: an explicit closing marker before the next marker / heading.
        close = None
        for k in range(i + 1, len(lines)):
            if in_code[k]:
                continue
            if CLOSE_LINE.match(lines[k]):
                close = k
                break
            if MARKER_LINE.match(lines[k]) or HEADING.match(lines[k]):
                break
        if close is not None:
            block = lines[i + 1:close]
            j = close + 1
        elif j < len(lines) and lines[j].lstrip().startswith(">"):
            # Extent 2 (the drafts' convention): the blockquote right below the marker.
            # The quote marks only say "alternative" in markdown; the paper text is plain.
            while j < len(lines) and lines[j].lstrip().startswith(">"):
                j += 1
            block = [re.sub(r"^\s*>\s?", "", ln) for ln in lines[i + 1:j]]
        else:
            # Extent 3 (discussion, conclusion): plain paragraphs, up to the next comment-only
            # line (another marker, or a structural note such as "ALL BRANCHES"), the next
            # heading or thematic break, or the end of the text.
            # A conditional ("B3, if audio failed") is one paragraph inside its parent
            # branch's block (discussion §6.2); the parent block runs past it.
            k = j
            while k < len(lines):
                if in_code[k]:
                    k += 1
                    continue
                if mk.kind == "conditional" and not lines[k].strip():
                    break
                if re.match(r"^\s*<!--.*-->\s*$", lines[k]):
                    sub = MARKER_LINE.match(lines[k])
                    sub_mk = parse_marker(sub.group("spec")) if sub else None
                    if not (mk.kind != "conditional" and sub_mk is not None
                            and sub_mk.kind == "conditional" and sub_mk.ids <= mk.ids):
                        break
                if HEADING.match(lines[k]) or lines[k].strip() == "---":
                    break
                k += 1
            block = lines[j:k]
            if mk.kind != "conditional" and any(MARKER_LINE.match(b) for b in block):
                block = resolve_branches(name, block, branch, report, nested=True)
            j = k
            extent3 += 1
        if not any(b.strip() for b in block):
            empty += 1
            block = [f"*(No text: an instruction for the M7 edit.)*"]
        items.append(("alt", (mk, "\n".join(block))))
        i = j

    if extent3 and not nested:
        report.note(name, f"{extent3} marker(s) with no blockquote below: each runs to the next "
                          "comment line, heading or '---'")
    if empty and not nested:
        report.note(name, f"{empty} marker(s) carry only an instruction (empty extent); boxed "
                          "with the instruction as title")
    alts = [v for t, v in items if t == "alt"]
    kinds: dict[str, int] = {}
    for mk, _ in alts:
        kinds[mk.kind] = kinds.get(mk.kind, 0) + 1
    if alts and not nested:
        report.note(name, f"{len(alts)} marked alternative(s): "
                          + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))

    def keep(mk: Marker) -> bool:
        if branch is None:
            return True
        if mk.kind == "splice":
            return mk.ids <= branch and len(branch) > 1
        if mk.conj:
            return mk.ids <= branch
        return bool(mk.ids & branch)

    spliced: set[str] = set()
    if branch is not None:
        for mk, _ in alts:
            if mk.kind == "splice" and keep(mk):
                spliced |= mk.ids

    out: list[str] = []
    for t, v in items:
        if t == "line":
            out.append(v)  # type: ignore[arg-type]
            continue
        mk, text = v  # type: ignore[misc]
        if branch is not None and mk.kind == "alt" and len(mk.ids) == 1 and mk.ids <= spliced \
                and len(branch) > 1:
            continue  # its splice sentence carries it beside the other branch
        if not keep(mk):
            continue
        text = process_inline_markers(text, branch, name, report)
        boxed = branch is None or mk.kind == "conditional"
        if boxed:
            opt = "[uncovered]" if mk.kind == "uncovered" else ""
            out.append(raw_block(f"\\begin{{branchbox}}{opt}{{{latex_escape(marker_title(mk))}}}"))
            out.append("")
            out.extend(text.split("\n"))
            out.append(raw_block("\\end{branchbox}"))
        else:
            out.append("")
            out.extend(text.split("\n"))
            out.append("")

    # Inline markers outside marker-line blocks: process per paragraph.
    joined = "\n".join(out)
    if INLINE_MARKER.search(joined):
        paras = re.split(r"(\n\s*\n)", joined)
        joined = "".join(
            process_inline_markers(p, branch, name, report) if INLINE_MARKER.search(p) else p
            for p in paras
        )
    return joined.split("\n")


# ------------------------------------------------------------- headings and tables


@dataclass
class HeadingPlan:
    shift: int
    section_from_h1: str | None


def parse_h1(h1: str | None, draft: Draft) -> tuple[str, str]:
    """'Draft — Appendix D: compute, ...' -> ('D', 'Compute, ...')."""
    if not h1:
        return draft.first, draft.title
    t = re.sub(r"^Draft\s*[—–-]\s*", "", h1).strip()
    t = re.sub(r"\s*\((?:expands|outline|draft)[^)]*\)\s*$", "", t, flags=re.I)
    num = draft.first
    m = re.match(r"^(?:§\s*(\d+)|Appendix\s+([A-Z]))\s*[:.—–-]?\s*(.*)$", t)
    if m:
        num = m.group(1) or m.group(2)
        t = m.group(3)
    t = t.strip() or draft.title
    return num, t[0].upper() + t[1:]


def plan_headings(lines: list[str], draft: Draft) -> HeadingPlan:
    in_code = split_lines_outside_fences(lines)
    for line, c in zip(lines, in_code):
        m = None if c else HEADING.match(line)
        if m and len(m.group(1)) == 2:
            num, _ = split_heading_number(m.group(2))
            if num and "." in num:
                return HeadingPlan(shift=0, section_from_h1=draft.title)
            return HeadingPlan(shift=-1, section_from_h1=None)
    return HeadingPlan(shift=-1, section_from_h1=None)


def number_headings(name: str, lines: list[str], plan: HeadingPlan, sec_num: str,
                    report: Report, after_subsection: int | None = None) -> list[str]:
    """Strip hand numbers; check them against LaTeX's counters; handle '.0' starts.

    `after_subsection`: the part continues section `sec_num` after that many
    subsections (a "continuation" part), so its first heading is a subsection."""
    in_code = split_lines_outside_fences(lines)
    counters = [0, 0, 0, 0]  # section, subsection, subsubsection, paragraph
    counter_names = ["section", "subsection", "subsubsection", "paragraph"]
    appendix = sec_num.isalpha()
    if plan.section_from_h1 is not None or after_subsection is not None:
        counters[0] = ord(sec_num) - 64 if appendix else int(sec_num or 0)
        counters[1] = after_subsection or 0
    else:
        counters[0] = (ord(sec_num) - 65 if appendix else int(sec_num or 1) - 1)
    out = []
    mismatches = 0
    for line, c in zip(lines, in_code):
        m = None if c else HEADING.match(line)
        if not m:
            out.append(line)
            continue
        level = len(m.group(1)) + plan.shift - 1  # 0 = section
        title = m.group(2)
        given, bare = split_heading_number(title)
        prefix = ""
        if 0 <= level < 4:
            counters[level] += 1
            for d in range(level + 1, 4):
                counters[d] = 0
            if given and given.split(".")[-1] == "0" and counters[level] == 1:
                counters[level] = 0
                prefix = raw_block(f"\\setcounter{{{counter_names[level]}}}{{-1}}")
            parts = [chr(64 + counters[0]) if appendix else str(counters[0])]
            parts += [str(x) for x in counters[1:level + 1]]
            expected = ".".join(parts)
            if given and level <= 2:
                if given != expected:
                    mismatches += 1
                    report.warn(name, f"heading '{title}' is numbered {given} in the draft "
                                      f"but LaTeX will number it {expected}")
        if given and level <= 2:
            title = bare
        elif given and level > 2:
            report.note(name, f"heading below \\subsubsection keeps its number: '{title}'")
        if prefix:
            out.append(prefix)
        out.append(f"{m.group(1)} {title}")
    if mismatches == 0:
        report.note(name, "every hand-written heading number matches LaTeX's numbering")
    return out


def normalise_tables(name: str, lines: list[str], report: Report) -> list[str]:
    """Pipe tables: caption paragraphs -> pandoc captions; separator dashes -> widths.

    Pandoc sizes a wide pipe table's columns by the number of dashes in its separator
    row. The drafts write '|---|---|' everywhere, which would give every column the same
    width (a 2-character ID column as wide as a sentence). We set the dashes in
    proportion to each column's longest cell, capped, so the widths follow the content.
    """
    in_code = split_lines_outside_fences(lines)
    out = list(lines)
    i = 0
    n_tables = n_caps = 0
    while i < len(out):
        if in_code[i] if i < len(in_code) else False:
            i += 1
            continue
        if (out[i].lstrip().startswith("|") and i + 1 < len(out)
                and re.match(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$", out[i + 1])):
            j = i
            while j < len(out) and out[j].lstrip().startswith("|"):
                j += 1
            rows = [split_row(r) for k, r in enumerate(out[i:j]) if k != 1]
            seps = split_row(out[i + 1])
            ncol = len(seps)
            widths = column_widths(rows, ncol)
            new_sep = []
            for c, s in enumerate(seps):
                s = s.strip()
                left, right = s.startswith(":"), s.endswith(":")
                dashes = "-" * widths[c]
                new_sep.append((":" if left else "") + dashes + (":" if right else ""))
            out[i + 1] = "|" + "|".join(new_sep) + "|"
            n_tables += 1
            # Caption: "**Table N. Title.** text" in the paragraph right above.
            k = i - 1
            while k >= 0 and not out[k].strip():
                k -= 1
            if k >= 0 and (k == i - 2 or k == i - 1):
                start = k
                while start > 0 and out[start - 1].strip():
                    start -= 1
                para = "\n".join(out[start:k + 1])
                cm = TABLE_CAPTION.match(para)
                if cm:
                    # LaTeX numbers the captioned tables 1, 2, ... in paper order (an
                    # uncaptioned one takes no number: postprocess). The prose cites the
                    # draft's number ("Table 4"), so the two must agree.
                    report.tables += 1
                    if cm.group("num") != str(report.tables):
                        report.warn(name, f"'Table {cm.group('num')}' is numbered "
                                          f"{cm.group('num')} in the draft but LaTeX will "
                                          f"number it {report.tables}")
                    rest = cm.group("rest").strip()
                    cap = "Table: **" + rest if not rest.startswith("**") else "Table: " + rest
                    cap = re.sub(r"\s*\n\s*", " ", cap)
                    out[start:k + 1] = [cap]
                    n_caps += 1
                    shift = (k + 1) - start - 1
                    i -= shift
                    j -= shift
                    in_code = split_lines_outside_fences(out)
            i = j
            continue
        i += 1
    if n_tables:
        report.note(name, f"{n_tables} pipe table(s): column widths set from content; "
                          f"{n_caps} '**Table N. ...**' paragraph(s) turned into captions")
    return out


def visible(cell: str) -> str:
    """Roughly what a cell prints: no markdown marks; math about a third of its source."""
    cell = re.sub(r"\$([^$]*)\$", lambda m: "x" * max(1, len(m.group(1)) // 3), cell)
    return re.sub(r"\*\*|`|\\", "", cell)


def column_widths(rows: list[list[str]], ncol: int) -> list[int]:
    """Relative column widths, in characters, for pandoc's separator row.

    Every column first gets its longest word (a column narrower than a word overflows);
    the rest of the line (about 100 characters at \\small, less the column gaps) goes
    to the columns with long prose, in proportion to how much longer than one word
    their longest cell is.
    """
    words, longest = [], []
    for c in range(ncol):
        cells = [visible(r[c]) for r in rows if c < len(r)]
        longest.append(max((len(x) for x in cells), default=3))
        words.append(max((len(w) for x in cells for w in re.split(r"[\s/]+", x)), default=3))
    # Code tokens and hashes get break points in the build (postprocess), so a very long
    # "word" need not fit on one line: cap it.
    words = [max(3, int(min(w, 18) * 1.3) + 1) for w in words]
    avail = 96 - 2.4 * ncol
    extra = avail - sum(words)
    slack = [max(0, l - w) for l, w in zip(longest, words)]
    if extra <= 0 or sum(slack) == 0:
        return words
    return [w + int(round(extra * s / sum(slack))) for w, s in zip(words, slack)]


def split_row(row: str) -> list[str]:
    r = row.strip()
    if r.startswith("|"):
        r = r[1:]
    if r.endswith("|") and not r.endswith("\\|"):
        r = r[:-1]
    cells, cur, tick = [], [], 0
    k = 0
    while k < len(r):
        ch = r[k]
        if ch == "\\" and k + 1 < len(r):
            cur.append(r[k:k + 2])
            k += 2
            continue
        if ch == "`":
            tick ^= 1
        if ch == "|" and not tick:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        k += 1
    cells.append("".join(cur).strip())
    return cells


BROKEN_MATH = re.compile(r"(?:(?<=[\s|(])|^)\$(?=[^\s$])([^$\n]*?\\[^$\n]*?)\s+\$(?=[\s,.;:)|]|$)",
                         re.M)


def fix_math_spacing(name: str, lines: list[str], report: Report) -> list[str]:
    """'$p_{\\mathrm{tgt}} = 1 - $ context' : pandoc reads a '$' preceded by a space as a
    literal dollar, so the TeX inside is printed escaped (and \\mathrm then fails outside
    math). Drop the space before the closing '$' and report the draft line."""
    in_code = split_lines_outside_fences(lines)
    out = []
    for line, c in zip(lines, in_code):
        if not c and BROKEN_MATH.search(line):
            for m in BROKEN_MATH.finditer(line):
                report.warn(name, f"inline math with a space before its closing $ (pandoc would "
                                  f"print it as text); fixed in the build: {m.group(0)!r}")
            line = BROKEN_MATH.sub(lambda m: f"${m.group(1)}$", line)
        out.append(line)
    return out


# ---------------------------------------------------------- inline transformations

PROTECT_BLOCKS = re.compile(
    r"(?ms)^(?P<f>[ \t]*(`{3,}|~{3,})).*?^[ \t]*\2[ \t]*$"  # fenced code
    r"|\$\$.*?\$\$"  # display math
    r"|(?<![\\$])\$(?=[^\s$])(?:\\.|[^$\\\n])+?(?<=[^\s\\])\$(?!\d)"  # inline math
)
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)


def map_plain(text: str, fn, pattern: re.Pattern[str] = PROTECT_BLOCKS) -> str:
    out, pos = [], 0
    for m in pattern.finditer(text):
        out.append(fn(text[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(fn(text[pos:]))
    return "".join(out)


def tbd_latex(body: str) -> str:
    body = squash(body).replace("`", "")
    return raw_inline(f"\\tbd{{{latex_escape(body)}}}")


def convert_placeholders(name: str, text: str, report: Report) -> str:
    counts = {"double": 0, "dash": 0, "curly": 0, "notes": 0}

    def sub_all(s: str) -> str:
        def d(m):
            counts["double"] += 1
            return tbd_latex(m.group("body"))

        def t(m):
            counts["dash"] += 1
            return tbd_latex(m.group("body"))

        def c(m):
            counts["curly"] += 1
            return tbd_latex(m.group("body"))

        def e(m):
            if m.group("tag") in EDIT_NOTE_SKIP:
                return m.group(0)
            counts["notes"] += 1
            body = latex_escape(squash(m.group("body")).replace("`", ""))
            return raw_inline(f"\\editnote{{{latex_escape(m.group('tag'))}}}{{{body}}}")

        s = EDIT_NOTE.sub(e, s)
        s = PH_DOUBLE.sub(d, s)
        s = PH_TBD_DASH.sub(t, s)
        s = PH_CURLY.sub(c, s)
        return s

    def outside_code(s: str) -> str:
        out, pos = [], 0
        for m in INLINE_CODE.finditer(s):
            out.append(sub_all(s[pos:m.start()]))
            inner = m.group(2).strip()
            whole = (PH_DOUBLE.fullmatch(inner) or PH_TBD_DASH.fullmatch(inner)
                     or PH_CURLY.fullmatch(inner))
            if whole and not s[m.end():m.end() + 2].startswith("{="):
                key = "double" if inner.startswith("[[") else ("dash" if inner.startswith("[") else "curly")
                counts[key] += 1
                out.append(tbd_latex(whole.group("body")))
            else:
                if (PH_DOUBLE.search(inner) or PH_TBD_DASH.search(inner)) and \
                        not s[m.end():m.end() + 2].startswith("{="):
                    report.note(name, f"placeholder inside a code span left as code: `{inner[:60]}`")
                out.append(m.group(0))
            pos = m.end()
        out.append(sub_all(s[pos:]))
        return "".join(out)

    text = map_plain(text, outside_code)
    # Report placeholders left inside math.
    for m in PROTECT_BLOCKS.finditer(text):
        if not m.group(0).lstrip().startswith(("```", "~~~")) and (
                PH_DOUBLE.search(m.group(0)) or PH_TBD_DASH.search(m.group(0))):
            report.warn(name, f"placeholder inside math left unconverted: {m.group(0)[:60]}")
    report.note(name, "placeholders -> \\tbd: {double} [[TBD…]], {dash} [TBD-…], "
                      "{curly} {{{{…}}}}; editorial flags -> \\editnote: {notes}".format(**counts))
    return text


def convert_citations(name: str, text: str, k2i: dict[str, str], i2k: dict[str, str],
                      report: Report) -> str:
    stats = {"cites": 0, "ids": 0}

    def one_group(m: re.Match[str]) -> str:
        body = m.group("body")
        items = [p for p in re.split(r"\s*;\s*", squash(body)) if p.strip()]
        pieces: list[tuple[str | None, str | None, str | None]] = []  # (key, loc, missing)
        for item in items:
            c = CITE_ONE.fullmatch(item.strip())
            if not c:
                # Not a citation group in the house style: leave it as text.
                report.note(name, f"citation-like bracket left as text: {squash(m.group(0))[:80]}")
                return m.group(0)
            aid, key, loc = c.group("id"), c.group("key") or c.group("key2"), c.group("loc")
            stats["ids"] += 1
            if key and key in k2i:
                if k2i[key] and k2i[key] != aid:
                    report.warn(name, f"key {key} is arXiv:{k2i[key]} in the bib, but the draft "
                                      f"pairs it with arXiv:{aid}")
                pieces.append((key, loc, None))
            elif aid in i2k:
                if key:
                    report.remapped.append(f"{name}: arXiv:{aid} `{key}` -> {i2k[aid]} "
                                           f"(draft key not in the bib)")
                pieces.append((i2k[aid], loc, None))
            else:
                report.unmapped.setdefault(aid, [])
                if name not in report.unmapped[aid]:
                    report.unmapped[aid].append(name)
                tag = f"arXiv:{aid}{'†' if c.group('dagger') else ''}" + (f", {loc}" if loc else "")
                pieces.append((None, None, tag))
            if loc:
                report.note(name, f"citation locator kept: arXiv:{aid} -> [{loc}]")
        stats["cites"] += 1
        keys = [k for k, _, _ in pieces if k]
        if all(k for k, _, _ in pieces) and not any(l for _, l, _ in pieces):
            return raw_inline(f"\\citep{{{','.join(dict.fromkeys(keys))}}}")
        if len(pieces) == 1 and pieces[0][0]:
            return raw_inline(f"\\citep[{latex_escape(pieces[0][1])}]{{{pieces[0][0]}}}")
        parts = []
        for k, l, miss in pieces:
            if k:
                parts.append(f"\\citealp[{latex_escape(l)}]{{{k}}}" if l else f"\\citealp{{{k}}}")
            else:
                parts.append(f"\\unmappedcite{{{latex_escape(miss)}}}")
        if not keys:
            return raw_inline("; ".join(parts))
        return raw_inline("(" + "; ".join(parts) + ")")

    def plain(s: str) -> str:
        return CITE_GROUP.sub(one_group, s)

    text = map_plain(text, plain)
    # Bare "arXiv:ID" mentions that were not in a citation bracket (outside code/raw).
    leftovers: list[str] = []

    def scan(s: str) -> str:
        leftovers.extend(BARE_ARXIV.findall(INLINE_CODE.sub("", s)))
        return s

    map_plain(text, scan)
    if leftovers:
        report.note(name, f"{len(leftovers)} arXiv mention(s) outside a citation bracket left as "
                          f"text: {', '.join(sorted(set(leftovers)))}")
    report.note(name, f"{stats['cites']} citation group(s), {stats['ids']} arXiv ID(s)")
    return text


REF_DEF = re.compile(r"^(?P<lead>[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?)\[(?!\^)(?P<label>[^\]\n]+)\]:",
                     re.M)


def escape_reference_definitions(name: str, text: str, report: Report) -> str:
    """'- [if C6 ∈ deciding]: text' (the results template's trigger notation) is, to
    markdown, a link reference definition: pandoc removes the line from the output and
    turns later '[if C6 ∈ deciding]' into a link. Escape the bracket so it stays text."""
    hits: list[str] = []

    def fix(m: re.Match[str]) -> str:
        hits.append(m.group("label"))
        return f"{m.group('lead')}\\[{m.group('label')}]:"

    text = map_plain(text, lambda s: REF_DEF.sub(fix, s))
    if hits:
        report.warn(name, f"{len(hits)} line(s) start with '[...]:', which markdown reads as a "
                          f"link reference definition (the line would vanish); escaped in the "
                          f"build. First: '[{hits[0][:50]}]:'")
    return text


# ------------------------------------------------------------------ pandoc + post


PANDOC_FROM = ("markdown+raw_attribute+pipe_tables+tex_math_dollars+smart"
               "-implicit_figures-auto_identifiers")


def run_pandoc(name: str, md: str, shift: int, report: Report) -> str:
    cmd = ["pandoc", "-f", PANDOC_FROM, "-t", "latex", "--wrap=preserve",
           f"--shift-heading-level-by={shift}", "--columns=72", "--no-highlight"]
    proc = subprocess.run(cmd, input=md, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"pandoc failed on {name}:\n{proc.stderr}")
    for line in proc.stderr.splitlines():
        if line.strip():
            report.warn(name, f"pandoc: {line.strip()}")
    return proc.stdout


COMBINING = {"\u0302": "hat", "\u0303": "tilde", "\u0304": "bar", "\u0305": "bar",
             "\u0307": "dot", "\u0308": "ddot", "\u20d7": "vec"}


def postprocess(name: str, tex: str, report: Report) -> str:
    # Combining accents (ρ̂ = ρ + U+0302) cannot be mapped per character: fold them
    # into \hat{...} on their base character.
    def comb(m: re.Match[str]) -> str:
        base, mark = m.group(1), m.group(2)
        return f"\\ensuremath{{\\{COMBINING[mark]}{{{UNICODE_MAP.get(base, base).replace(chr(92) + 'ensuremath', '')}}}}}"

    tex = re.sub(r"(\S)([" + "".join(COMBINING) + "])", comb, tex)

    # Long \texttt paths (prereg/mu-v1/degeneracy_report.json) cannot break and run
    # into the margin. Allow a break after '/', '_', '.' and '-' inside \texttt.
    def breakable(m: re.Match[str]) -> str:
        inner = m.group(1)
        inner = re.sub(r"(/|\\_|(?<=\w)\.(?=\w)|(?<=\w)-(?=\w))", r"\1\\allowbreak{}", inner)
        # Hashes (sha256, commit ids) have no break points at all: allow one every 8.
        inner = re.sub(r"([0-9a-fA-F]{8})(?=[0-9a-fA-F]{6})", r"\1\\allowbreak{}", inner)
        return f"\\texttt{{{inner}}}"

    tex = re.sub(r"\\texttt\{((?:[^{}]|\{\})*)\}", breakable, tex)

    # The drafts' tables are wide: set them one size down (\small), and two sizes down
    # (\footnotesize) when they have six columns or more.
    # longtable steps the table counter for every table, captioned or not, so an
    # uncaptioned one would take a number and push every later "Table n" off the draft's
    # numbering (which normalise_tables checks). main.tex's \uncaptionedtable gives the
    # number back and keeps the table's hyperref anchor apart.
    uncaptioned = 0

    def shrink(m: re.Match[str]) -> str:
        nonlocal uncaptioned
        spec = m.group(0).split("\\toprule", 1)[0]
        wide = spec.count("\\real{") >= 6 or re.match(
            r"\\begin\{longtable\}\[\]\{@\{\}[lcr]{6,}@\{\}\}", spec)
        size = "\\footnotesize" if wide else "\\small"
        give_back = ""
        if "\\caption" not in m.group(0):
            uncaptioned += 1
            give_back = "\\uncaptionedtable\n"
        return f"\\begingroup{size}\n{give_back}" + m.group(0) + "\n\\endgroup"

    tex = re.sub(r"\\begin\{longtable\}.*?\\end\{longtable\}", shrink, tex, flags=re.S)
    if uncaptioned:
        report.note(name, f"{uncaptioned} uncaptioned table(s): no table number taken")

    # Code blocks: pandoc writes plain verbatim, whose long lines (shell commands,
    # hashes) run off the page. fvextra's Verbatim wraps them, smaller.
    n_code = tex.count("\\begin{verbatim}")
    if n_code:
        tex = tex.replace("\\begin{verbatim}",
                          "\\begin{Verbatim}[breaklines,breakanywhere,fontsize=\\small]")
        tex = tex.replace("\\end{verbatim}", "\\end{Verbatim}")
        report.note(name, f"{n_code} code block(s) typeset as wrapped Verbatim (placeholders "
                          "inside code stay literal)")
    return tex


# ------------------------------------------------------------------------ unicode

_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon", "ϵ": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "vartheta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma",
    "ς": "varsigma", "τ": "tau", "υ": "upsilon", "φ": "varphi", "ϕ": "phi", "χ": "chi",
    "ψ": "psi", "ω": "omega", "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda",
    "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma", "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
}
UNICODE_MAP: dict[str, str] = {k: f"\\ensuremath{{\\{v}}}" for k, v in _GREEK.items()}
UNICODE_MAP.update({
    "ο": "\\ensuremath{o}",
    "×": "\\ensuremath{\\times}", "÷": "\\ensuremath{\\div}", "·": "\\ensuremath{\\cdot}",
    "±": "\\ensuremath{\\pm}", "∓": "\\ensuremath{\\mp}", "−": "\\ensuremath{-}",
    "≈": "\\ensuremath{\\approx}", "≃": "\\ensuremath{\\simeq}", "≅": "\\ensuremath{\\cong}",
    "≤": "\\ensuremath{\\leq}", "≥": "\\ensuremath{\\geq}", "≠": "\\ensuremath{\\neq}",
    "≲": "\\ensuremath{\\lesssim}", "≳": "\\ensuremath{\\gtrsim}", "≪": "\\ensuremath{\\ll}",
    "≫": "\\ensuremath{\\gg}", "∼": "\\ensuremath{\\sim}", "∝": "\\ensuremath{\\propto}",
    "≡": "\\ensuremath{\\equiv}", "∞": "\\ensuremath{\\infty}", "∈": "\\ensuremath{\\in}",
    "∉": "\\ensuremath{\\notin}", "⊂": "\\ensuremath{\\subset}", "⊆": "\\ensuremath{\\subseteq}",
    "∪": "\\ensuremath{\\cup}", "∩": "\\ensuremath{\\cap}", "∑": "\\ensuremath{\\sum}",
    "∏": "\\ensuremath{\\prod}", "√": "\\ensuremath{\\surd}", "∂": "\\ensuremath{\\partial}",
    "∇": "\\ensuremath{\\nabla}", "⊙": "\\ensuremath{\\odot}", "⊗": "\\ensuremath{\\otimes}",
    "⊕": "\\ensuremath{\\oplus}", "∘": "\\ensuremath{\\circ}", "∅": "\\ensuremath{\\emptyset}",
    "∀": "\\ensuremath{\\forall}", "∃": "\\ensuremath{\\exists}", "¬": "\\ensuremath{\\neg}",
    "∧": "\\ensuremath{\\wedge}", "∨": "\\ensuremath{\\vee}", "⋯": "\\ensuremath{\\cdots}",
    "→": "\\ensuremath{\\rightarrow}", "←": "\\ensuremath{\\leftarrow}",
    "↔": "\\ensuremath{\\leftrightarrow}", "⇒": "\\ensuremath{\\Rightarrow}",
    "⇔": "\\ensuremath{\\Leftrightarrow}", "↑": "\\ensuremath{\\uparrow}",
    "↓": "\\ensuremath{\\downarrow}", "↦": "\\ensuremath{\\mapsto}",
    "⌊": "\\ensuremath{\\lfloor}", "⌋": "\\ensuremath{\\rfloor}",
    "⌈": "\\ensuremath{\\lceil}", "⌉": "\\ensuremath{\\rceil}",
    "⟨": "\\ensuremath{\\langle}", "⟩": "\\ensuremath{\\rangle}", "‖": "\\ensuremath{\\|}",
    "ℓ": "\\ensuremath{\\ell}", "ℝ": "\\ensuremath{\\mathbb{R}}", "ℕ": "\\ensuremath{\\mathbb{N}}",
    "′": "\\ensuremath{'}", "″": "\\ensuremath{''}", "°": "\\ensuremath{^{\\circ}}",
    "¹": "\\ensuremath{^{1}}", "²": "\\ensuremath{^{2}}", "³": "\\ensuremath{^{3}}",
    "ᵀ": "\\ensuremath{^{\\top}}", "⁺": "\\ensuremath{^{+}}", "⁻": "\\ensuremath{^{-}}",
    "¼": "\\ensuremath{\\tfrac{1}{4}}", "½": "\\ensuremath{\\tfrac{1}{2}}",
    "¾": "\\ensuremath{\\tfrac{3}{4}}", "§": "\\S{}", "¶": "\\P{}",
    "–": "\\textendash{}", "—": "\\textemdash{}", "†": "\\ensuremath{^{\\dagger}}",
    "‡": "\\ensuremath{^{\\ddagger}}", "…": "\\ldots{}", "•": "\\textbullet{}",
    "◆": "\\ensuremath{\\blacklozenge}", "◇": "\\ensuremath{\\lozenge}",
    "✓": "\\ensuremath{\\checkmark}", "✗": "\\ensuremath{\\times}", "€": "\\texteuro{}",
    "\u00a0": "~", "\u2009": "\\,", "\u202f": "\\,", "\u2011": "-", "\u2010": "-",
    "\u200b": "", "\u2212": "\\ensuremath{-}",
})
UNICODE_MAP.update({chr(0x2070 + d): f"\\ensuremath{{^{{{d}}}}}" for d in (0, 4, 5, 6, 7, 8, 9)})
UNICODE_MAP.update({chr(0x2080 + d): f"\\ensuremath{{_{{{d}}}}}" for d in range(10)})
# Characters LaTeX's utf8 + T1 already typeset correctly in text: leave them alone.
LATEX_NATIVE = set("‘’“”«»¡¿")


def write_unicode_tex(texts: list[str], report: Report) -> None:
    seen: dict[str, int] = {}
    for t in texts:
        for ch in t:
            if ord(ch) > 127:
                seen[ch] = seen.get(ch, 0) + 1
    lines = ["% Generated by build.py: a definition for every non-ASCII character in the",
             "% built sections that pdflatex's utf8 + T1 setup would not typeset (or would",
             "% typeset only in text mode). Greek and math symbols use \\ensuremath, so they",
             "% work both in running text and inside $...$."]
    for ch in sorted(seen):
        if ch in UNICODE_MAP:
            lines.append(f"\\DeclareUnicodeCharacter{{{ord(ch):04X}}}{{{UNICODE_MAP[ch]}}}"
                         f" % {unicodedata.name(ch, '?')}")
        elif ch in LATEX_NATIVE or (unicodedata.category(ch).startswith("L") and ord(ch) < 0x250):
            continue
        else:
            report.warn("unicode", f"no mapping for U+{ord(ch):04X} {unicodedata.name(ch, '?')} "
                                   f"({seen[ch]}x); typeset as a red marker")
            lines.append(f"\\DeclareUnicodeCharacter{{{ord(ch):04X}}}"
                         f"{{\\unicodemissing{{U+{ord(ch):04X}}}}}")
    (BUILD / "unicode.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------ figures

# tools/figures.py writes each snippet's caption draft into its comment header: this line,
# then the caption (already LaTeX), one "%   "-indented line per wrapped line.
CAPTION_HEAD = "% Caption draft"
CAPTION_LINE = "%   "


def write_figure_captions(report: Report) -> list[str]:
    """build/figcaptions.tex: one \\jepacap@<snippet> macro per snippet's caption draft.

    The drafts come from the figures module's CAPTION_* constants, whose pre-registered
    thresholds a test checks (tests/analysis/test_analysis_figures.py). Reading them from the
    snippets, instead of copying them into main.tex, keeps the printed caption the one the
    snippet was generated with: a regenerated snippet brings its caption along. A snippet
    without a usable draft gets no macro, and main.tex then prints a red \\tbd.
    Returns the captions, for the unicode scan."""
    lines = ["% Generated by build.py: the caption draft in each figure snippet's header",
             "% (docs/paper/latex/figures/*.tex, written by tools/figures.py). main.tex's",
             "% \\figstub prints \\jepacap@<snippet> as the caption."]
    captions = []
    for path in sorted(FIGURES.glob("*.tex")):
        head = path.read_text(encoding="utf-8").split("\n")
        start = next((i for i, ln in enumerate(head) if ln.startswith(CAPTION_HEAD)), None)
        if start is None:
            continue
        body = []
        for ln in head[start + 1:]:
            if not ln.startswith(CAPTION_LINE):
                break
            body.append(ln[len(CAPTION_LINE):].strip())
        caption = " ".join(body)
        if not caption or "#" in caption or caption.count("{") != caption.count("}"):
            report.warn("figures", f"{path.name}: no usable caption draft (empty, a '#', or "
                                   "unbalanced braces); the figure keeps a red \\tbd caption")
            continue
        lines.append(f"\\expandafter\\def\\csname jepacap@{path.stem}\\endcsname{{{caption}}}")
        captions.append(caption)
        report.note("figures", f"caption draft of {path.name}: {len(caption.split())} words")
    (BUILD / "figcaptions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return captions


# ------------------------------------------------------------------------- driver


def paper_lines(draft: Draft, report: Report,
                renumber: dict[str, str]) -> tuple[list[str], str | None, int]:
    """A draft part's paper text, as the diagram step sees it.

    Returns (lines, the draft's H1, the number of draft lines before lines[0], less the lines
    the filters dropped): the front matter, the reader notes and the other part of a split
    draft are gone, and references to moved subsections are renumbered. render_diagrams.py
    calls this too, so it renders exactly the blocks that the build replaces."""
    text = (DRAFTS / f"{draft.file}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    lines, h1, offset = keep_paper_text(draft.name, text, report)
    lines, cut = take_part(draft, lines, report)
    continuation = draft.kind == "continuation"
    lines = renumber_refs(draft.name, lines, renumber, report, headings=continuation)
    if continuation:
        # "(appendix material)" says where a heading belongs; in the appendix it is noise.
        lines = [re.sub(r"\s*\(appendix material\)\s*$", "", ln) if HEADING.match(ln) else ln
                 for ln in lines]
    return lines, h1, offset + cut


def build_draft(draft: Draft, branch: set[str] | None, k2i, i2k, report: Report,
                renumber: dict[str, str] | None = None,
                starts: dict[str, int] | None = None,
                renders: dict[str, str] | None = None) -> str:
    path = DRAFTS / f"{draft.file}.md"
    slug = draft.name
    renumber = renumber or {}
    if not path.exists():
        report.warn(draft.name, f"missing draft {path.relative_to(ROOT)}; writing a stub")
        if draft.kind == "abstract":
            return f"\\tbd{{abstract not drafted yet: docs/paper/drafts/{draft.name}.md}}\n"
        if draft.kind == "continuation":
            return f"% {draft.name}: its source draft {draft.file}.md is missing\n"
        return (f"\\section{{{draft.title}}}\\label{{sec:{slug}}}\n\n"
                f"\\tbd{{draft not written yet: docs/paper/drafts/{latex_escape(draft.name)}.md}}\n")

    def relines(ls: list[str]) -> list[str]:
        # Passes may insert multi-line strings (raw blocks); keep one line per item so
        # the next pass sees fences and headings where they are.
        return "\n".join(ls).split("\n")

    lines, h1, line0 = paper_lines(draft, report, renumber)
    continuation = draft.kind == "continuation"
    lines = relines(replace_mermaid(draft, lines, report, line0, renders or {}))
    quoted_abstract = draft.kind == "abstract" and any(ln.startswith(">") for ln in lines)
    if quoted_abstract:
        # The abstract draft's convention: the paper text (the shared opening and every
        # block) is blockquoted; everything unquoted is a note (headings, the uncovered
        # section's explanation, the word-count table). Keep only quotes and markers.
        kept = [ln for ln in lines
                if not ln.strip() or ln.lstrip().startswith(">") or MARKER_LINE.match(ln)
                or CLOSE_LINE.match(ln)]
        report.note(draft.name, f"abstract: kept only blockquoted text and markers; dropped "
                                f"{sum(1 for ln in lines if ln.strip()) - sum(1 for ln in kept if ln.strip())}"
                                " unquoted line(s) (headings, notes, the word-count table)")
        lines = kept
    lines = relines(resolve_branches(draft.name, lines, branch, report))
    if quoted_abstract:
        lines = [re.sub(r"^\s*>\s?", "", ln) for ln in lines]

    sec_num = draft.first
    section_tex = ""
    if draft.kind == "abstract":
        # The abstract environment carries its own title: drop the draft's headings.
        lines = [ln for ln in lines if not HEADING.match(ln)]
        plan = HeadingPlan(shift=-1, section_from_h1=None)
    elif continuation:
        # '### A.9' -> \subsection, '#### A.9.1' -> \subsubsection, after the host's A.n.
        plan = HeadingPlan(shift=-1, section_from_h1=None)
        lines = relines(number_headings(draft.name, lines, plan, sec_num, report,
                                        after_subsection=(starts or {}).get(draft.name, 0)))
    else:
        plan = plan_headings(lines, draft)
        if plan.section_from_h1 is not None:
            num, title = parse_h1(h1, draft)
            if num != draft.first:
                report.warn(draft.name, f"H1 says section {num}, main.tex places it at "
                                        f"{draft.first}")
            sec_num = draft.first
            section_tex = f"\\section{{{latex_escape(draft.title)}}}\\label{{sec:{slug}}}\n\n"
            report.note(draft.name, f"## headings are subsections; build.py emits "
                                    f"\\section{{{draft.title}}} (H1 reads '{title}')")
        lines = relines(number_headings(draft.name, lines, plan, sec_num, report))
    lines = relines(normalise_tables(draft.name, lines, report))
    lines = fix_math_spacing(draft.name, lines, report)

    md = "\n".join(lines) + "\n"
    md = convert_citations(draft.name, md, k2i, i2k, report)
    md = convert_placeholders(draft.name, md, report)
    md = escape_reference_definitions(draft.name, md, report)
    (BUILD / "md" / f"{slug}.md").write_text(md, encoding="utf-8")

    tex = run_pandoc(draft.name, md, plan.shift, report)
    # Prefix pandoc's labels with the draft, but not a figure's: \label{fig:F1} is what
    # main.tex's \figstub floats use too, one namespace for every figure id.
    tex = re.sub(r"\\label\{(?!fig:)", f"\\\\label{{{slug}:", tex)
    tex = postprocess(draft.name, tex, report)
    part = f" (the part {'before' if draft.upto else 'from'} /{draft.upto or draft.after}/)" \
        if draft.upto or draft.after else ""
    header = (f"% Generated by docs/paper/latex/build.py from docs/paper/drafts/{draft.file}.md"
              f"{part}.\n% Do not edit: edit the draft and rebuild.\n")
    if plan.section_from_h1 is None and draft.kind not in ("abstract", "continuation"):
        # Label the draft's first \section so main.tex can refer to it.
        tex = re.sub(r"(\\section\{[^\n]*?\})(\\label\{[^}]*\})?",
                     lambda m: m.group(1) + (m.group(2) or "") + f"\\label{{sec:{slug}}}",
                     tex, count=1)
    return header + section_tex + tex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--branch", default="all",
                    help="'all' (default: every alternative, boxed and labelled), or one "
                         "branch B0..B9, or a comma list such as B1,B5 for co-occurring branches")
    ap.add_argument("--title", default="T1", choices=TITLES,
                    help="the title: T1, fixed under every outcome by the investigator's "
                         "ruling of 2026-11-30 (docs/paper/outline.md §1)")
    args = ap.parse_args()

    if args.branch.lower() == "all":
        branch = None
    else:
        branch = {b.strip().upper() for b in args.branch.split(",") if b.strip()}
        bad = branch - set(BRANCHES)
        if bad or not branch:
            ap.error(f"--branch must be 'all' or among {', '.join(BRANCHES)}; got {args.branch}")

    BUILD.mkdir(exist_ok=True)
    (BUILD / "md").mkdir(exist_ok=True)
    report = Report()
    k2i, i2k, bib_src = prepare_bib(report)
    print(f"bibliography: {bib_src} ({len(k2i)} entries) -> build/references.bib", file=sys.stderr)

    texts = []
    present = []
    sources = list(dict.fromkeys(d.file for d in PAPER))
    renumber, starts = continuation_map(report)
    renders = load_diagram_index(report)
    for d in PAPER:
        tex = build_draft(d, branch, k2i, i2k, report, renumber=renumber, starts=starts,
                          renders=renders)
        (BUILD / f"{d.name}.tex").write_text(tex, encoding="utf-8")
        texts.append(tex)
        if (DRAFTS / f"{d.file}.md").exists() and d.file not in present:
            present.append(d.file)

    label = "all (every alternative boxed)" if branch is None else ",".join(sorted(branch))
    info = [
        "% Generated by build.py: what this build contains.",
        f"\\def\\titlechoice{{{args.title}}}",
        f"\\newcommand{{\\buildbranch}}{{{latex_escape(label)}}}",
        f"\\newcommand{{\\buildbib}}{{{latex_escape(bib_src)}}}",
        f"\\newcommand{{\\builddrafts}}{{{len(present)} of {len(sources)}}}",
    ]
    (BUILD / "buildinfo.tex").write_text("\n".join(info) + "\n", encoding="utf-8")
    texts += write_figure_captions(report)
    write_unicode_tex(texts, report)

    # A plain-text summary for whoever reads the build log later.
    rep = [f"branch: {label}", f"title: {args.title}", f"bibliography: {bib_src}",
           f"drafts present: {', '.join(present)}", ""]
    rep.append(f"unmapped arXiv IDs ({len(report.unmapped)}):")
    rep += [f"  {aid}  ({', '.join(ds)})" for aid, ds in sorted(report.unmapped.items())]
    rep.append(f"\nkeys replaced by the bib's key for the same eprint ({len(report.remapped)}):")
    rep += [f"  {r}" for r in report.remapped]
    rep.append(f"\nwarnings ({len(report.warnings)}):")
    rep += [f"  {w}" for w in report.warnings]
    rep.append("\nper-draft notes:")
    for d, ns in report.notes.items():
        rep.append(f"  {d}:")
        rep += [f"    - {n}" for n in ns]
    (BUILD / "build-report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")

    if report.unmapped:
        print(f"unmapped arXiv IDs ({len(report.unmapped)}): "
              + ", ".join(sorted(report.unmapped)), file=sys.stderr)
    print(f"built {len(present)} of {len(sources)} drafts into {BUILD.relative_to(ROOT)}/ "
          f"(branch {label}); details in build/build-report.txt", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
