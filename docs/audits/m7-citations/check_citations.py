"""M7 citation audit: collect every cited arXiv ID, check key/ID pairing, compare the bib to the archived API responses.

Run from the repository root:  python -I docs/audits/m7-citations/check_citations.py
Reads  docs/paper/references.bib, docs/paper/drafts/*.md, docs/audits/m7-citations/arxiv-batch-*.xml
Writes docs/audits/m7-citations/citation-check.csv and prints a summary. Network: none.
"""

import csv
import pathlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter

root = pathlib.Path("docs/paper")
out = pathlib.Path("docs/audits/m7-citations")
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
# The Draft(...) list of docs/paper/latex/build.py (results-template is typeset from results.md).
TYPESET = [
    "abstract",
    "introduction",
    "related-work",
    "methods",
    "results",
    "discussion",
    "threats-to-validity",
    "conclusion",
    "appendix-preregistration",
    "appendix-reproducibility",
]
# A new-style arXiv ID: YYMM.NNNN (April 2007 to 2014) or YYMM.NNNNN (2015 on), not part of a longer
# number. The grammar check keeps table values such as 7731.765625 from passing as IDs.
IDRE = re.compile(r"(?<![\d.])\d{4}\.\d{4,5}(?!\d)")


def arxiv_shaped(i):
    yy, mm, digits = int(i[:2]), int(i[2:4]), len(i) - 5
    return 1 <= mm <= 12 and (yy, mm) >= (7, 4) and yy <= 29 and digits == (4 if yy < 15 else 5)


def ids_in(text):
    return [i for i in IDRE.findall(text) if arxiv_shaped(i)]


def norm(s):
    s = (
        re.sub(r"\\[a-zA-Z]+\s*", " ", s)
        .replace("$", "")
        .replace("{", "")
        .replace("}", "")
        .replace("\\", "")
    )
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "", s)


api = {}
for f in sorted(out.glob("arxiv-batch-*.xml")):
    for e in ET.parse(f).getroot().findall("a:entry", NS):
        m = re.match(r"http://arxiv.org/abs/(.+?)(v\d+)$", e.find("a:id", NS).text)
        api[m.group(1)] = {
            "v": m.group(2),
            "title": " ".join(e.find("a:title", NS).text.split()),
            "published": e.find("a:published", NS).text,
            "updated": e.find("a:updated", NS).text,
            "authors": [
                " ".join(a.find("a:name", NS).text.split()) for a in e.findall("a:author", NS)
            ],
            "prim": e.find("x:primary_category", NS).get("term"),
            "summary": e.find("a:summary", NS).text,
            "comment": getattr(e.find("x:comment", NS), "text", None),
        }

bib = (root / "references.bib").read_text()
entries = {}
for m in re.finditer(r"@misc\{([^,]+),(.*?)\n\}", bib, re.DOTALL):
    fields = m.group(2)
    f = lambda k, body=fields: re.search(
        rf"\b{k}\s*=\s*\{{(.*)\}},?\s*$", body, re.MULTILINE
    ).group(1)
    entries[m.group(1)] = {
        "title": f("title"),
        "author": f("author"),
        "year": f("year"),
        "eprint": f("eprint"),
        "prim": f("primaryClass"),
        "url": f("url"),
    }

# --- collect: every [ ... arXiv:ID ... ] group, split on ';' so each ID pairs with its own key
problems, cited_ids, cited_keys, n_cites = [], set(), set(), 0
files = {p.stem: p for p in (root / "drafts").glob("*.md")}
for name in sorted(files):
    text = files[name].read_text()
    for g in re.finditer(r"\[([^\]]*arXiv:[^\]]*)\]", text):
        for seg in g.group(1).split(";"):
            ids = ids_in(seg)
            keys = re.findall(r"`([^`]+)`", seg)
            n_cites += len(ids)
            for i in ids:
                if name in TYPESET:
                    cited_ids.add(i)
                if i not in {e["eprint"] for e in entries.values()}:
                    problems.append((name, "ID not in bib", i))
            for k in keys:
                if name in TYPESET:
                    cited_keys.add(k)
                if k not in entries:
                    problems.append((name, "key not in bib", k))
                elif ids and entries[k]["eprint"] not in ids:
                    problems.append((name, "key/ID mismatch", k, ids))
    for i in ids_in(text):  # any bare ID, not only inside brackets
        if i not in {e["eprint"] for e in entries.values()}:
            problems.append((name, "bare ID not in bib", i))

rows = []
for key, e in entries.items():
    a = api.get(e["eprint"])
    r = {"key": key, "arxiv_id": e["eprint"], "cited_in_typeset": e["eprint"] in cited_ids}
    if not a:
        r["status"] = "NOT FOUND"
        rows.append(r)
        continue
    bauth = re.split(r"\s+and\s+(?![^{]*\})", e["author"])
    r.update(
        latest_version=a["v"],
        first_version_date=a["published"][:10],
        latest_update=a["updated"][:10],
        title_match=norm(e["title"]) == norm(a["title"]),
        first_author_match=norm(bauth[0].split(",")[0]) in norm(a["authors"][0]),
        year_match=e["year"] == a["published"][:4],
        all_authors_match=len(bauth) == len(a["authors"])
        and all(
            norm(b.split(",")[0]) in norm(x) and norm(b.split(",")[-1]) in norm(x)
            for b, x in zip(bauth, a["authors"])
        ),
        category_match=e["prim"] == a["prim"],
        withdrawn="withdrawn" in (a["title"] + (a["comment"] or "") + a["summary"][:300]).lower(),
    )
    r["status"] = (
        "OK"
        if (
            r["title_match"]
            and r["first_author_match"]
            and r["year_match"]
            and r["all_authors_match"]
            and not r["withdrawn"]
        )
        else "DIFF"
    )
    rows.append(r)

with open(out / "citation-check.csv", "w", newline="") as fh:
    w = csv.DictWriter(
        fh, fieldnames=list(rows[0].keys()) + [k for k in rows[-1] if k not in rows[0]], restval=""
    )
    w.writeheader()
    w.writerows(rows)
print(
    "bib entries",
    len(entries),
    "| API entries",
    len(api),
    "| citation instances (all drafts)",
    n_cites,
)
print("distinct IDs cited in typeset drafts", len(cited_ids), "| distinct keys", len(cited_keys))
print(
    "status",
    dict(Counter(r["status"] for r in rows)),
    "| versions",
    dict(sorted(Counter(r.get("latest_version") for r in rows).items())),
)
print(
    "bib IDs not cited in a typeset draft:",
    sorted(e["eprint"] for e in entries.values() if e["eprint"] not in cited_ids),
)
print("problems:", problems or "none")
