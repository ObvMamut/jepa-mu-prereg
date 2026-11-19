"""The scoop sweep: review 1's eight arXiv queries, re-run by hand (plan Task 24; digest D G-17,
§0 item 9; 05:871-875 (G4), 05:1040-1041 (weekly scoop watch), 05:1241-1242 (cadence);
rulings §3).

Why it exists. The study's claim is only new if nobody published the μ-to-benefit bridge first.
Review 1 checked that live on 2026-11-09 with eight arXiv API queries (q1-q8), but its raw XML
lived in a lost scratchpad and its queries were written as prose ("2026-only", "20 newest", a dated
freshness window). G4 and every weekly scoop watch must re-run *the same* queries, so this module
pins them as exact Atom ``search_query`` strings (D G-17), saves every raw response with its
sha256, and lists the papers that are new since the previous sweep. A person then reads the new
titles; the executor writes one relevance paragraph per μ-bridge or transplant-benefit-prediction
hit, and the user rules "scoop" or "clean" (05:871-875). This module never decides that.

The transcription (D G-17; each base string is review 1's table cell, verbatim, and a test reads
them back from the review):

* ``QUERIES`` holds q1-q8 as review 1 wrote them.
* "2026-only" (q2, q5) is ``submittedDate:[202601010000 TO <now>]``.
* q6's "Sep-Nov 2026" is review 1's own window, kept fixed: ``[202609010000 TO 202611302359]``.
  From December 2026 on it finds nothing new by construction; q8 is the freshness query.
* "(20 newest)" (q3) and "(30)" (q7) are ``max_results``; every query is sorted by submission
  date, newest first (review 1: "sorted by submission date").
* q8's window starts ``Q8_OVERLAP`` (7 days) before the previous sweep's date (review 1's own,
  2026-11-09, until a sweep exists here) and ends now (R-T24c, superseding G-17's literal "starts
  at the previous sweep's date"). Why: arXiv dates a paper by its v1 ``submittedDate``, but lists
  it only once it is announced, a day or more later (a Friday-to-Monday submission is announced
  the following week). A paper submitted before the previous sweep and announced after it falls
  outside a window that starts at that sweep, and G-17's contract is that no scoop is missed
  silently. The overlap is re-fetched every week and ``new_hits`` drops what an earlier sweep
  already returned, so the cost is a few repeated entries.
* A window is appended to the base string as `` AND submittedDate:[A TO B]``, in UTC (arXiv's
  submittedDate is GMT, to the minute).
* Plus an ``id_list=2610.02344`` request: the μ paper's current version (review 1: "still v1").

Completeness. Every other query is asked for ``MAX_RESULTS`` (200) entries. A sweep refuses a
response with fewer entries than ``min(totalResults, max_results)`` (an incomplete answer) and an
uncapped query whose ``totalResults`` exceeds 200 (truncated): a scoop must never be missed
silently. ``counts`` are arXiv's ``totalResults``.

Network. Only the free, keyless arXiv Atom API (``export.arxiv.org/api/query``), 3 s apart as
arXiv asks, with a neutral User-Agent (no project or user name) and nothing about the user in any
request; a dropped or malformed HTTP response is a refusal (``OSError``), never a partial sweep.
``sweep`` takes
``fetch`` as an argument: the tests feed it fixture XML and never touch the network (rulings §3);
only ``tools/scoop_sweep.py`` and ``tools/weekly.py --scoop``, run by hand, pass ``http_fetch``.
There is no scheduler (D G-16; the user's standing rule against unrequested scheduled work).

Records. ``results/scoop/{date}/`` holds ``q1.xml`` ... ``q8.xml`` and ``id_list.xml`` (the raw
responses, byte for byte) and ``sweep.json`` (the queries, counts, each XML's sha256, the hits,
the new hits and the watched version). A sweep is written into a hidden ``.{date}.partial``
directory and renamed into place only once complete, so a dated directory is always a whole
sweep, and it is never overwritten: a second sweep on the same UTC date is refused.
``read_sweep`` re-checks every XML file against its recorded sha256.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

from jepa_mu.utils.log import atomic_write_bytes, atomic_write_json

API_URL = "https://export.arxiv.org/api/query"  # keyless and free (rulings §3)
USER_AGENT = "atom-client/1.0"  # neutral on purpose: no project, no name, no address
WATCHED_ID = "2610.02344"  # the μ paper: its version is checked at every sweep (05:871-875)
ID_LIST = "id_list"  # the version check's file stem and sha256 key
REVIEW1_DATE = date(2026, 11, 9)  # review 1's live sweep: q8's start until a sweep exists here
YEAR_2026 = "202601010000"  # "2026-only" (q2, q5)
Q6_WINDOW = ("202609010000", "202611302359")  # review 1's "Sep-Nov 2026", fixed
Q8_OVERLAP = timedelta(days=7)  # q8 starts this long before the previous sweep (R-T24c)
MAX_RESULTS = 200  # every query not capped below; above it a sweep refuses (truncated)
CAPPED: Mapping[str, int] = MappingProxyType({"q3": 20, "q7": 30})  # "(20 newest)", "(30)"
SLEEP_S = 3.0  # arXiv's API etiquette: 3 s between calls
SWEEP_JSON = "sweep.json"

# Review 1's table (research/question/reviews/review-1-mu-preflight-gauge.md, section 1), verbatim.
QUERIES: tuple[tuple[str, str], ...] = (
    ("q1", 'all:"stability ratio" AND all:"JEPA"'),
    ("q2", 'abs:"stability ratio" AND cat:cs.LG'),
    ("q3", 'abs:"JEPA" AND abs:"transferability"'),
    ("q4", 'abs:"joint-embedding" AND abs:"when pretraining helps"'),
    ("q5", 'abs:"JEPA" AND abs:"before training"'),
    ("q6", 'abs:"JEPA" AND (abs:"time series" OR abs:"tabular")'),
    ("q7", 'abs:"JEPA" AND abs:"predict" AND abs:"benefit"'),
    ("q8", 'all:"JEPA"'),
)

_ATOM = "http://www.w3.org/2005/Atom"
_NS = {"a": _ATOM, "os": "http://a9.com/-/spec/opensearch/1.1/"}
_ENTRY_ID_RE = re.compile(r"^https?://arxiv\.org/abs/(?P<id>.+)v(?P<v>\d+)$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Hit:
    """One entry of a response: ``submitted`` is the first version's date (Atom ``published``);
    ``query_id`` is the query that returned it (``""`` straight out of ``parse_atom``)."""

    arxiv_id: str
    version: int
    title: str
    submitted: date
    query_id: str


@dataclass(frozen=True)
class ScoopSweep:
    """One sweep (module docstring). ``queries`` are ``queries()``'s dicts (``id``,
    ``search_query``, ``max_results``, ``window``); ``counts`` is ``totalResults`` per query id;
    ``xml_sha256`` covers q1-q8 and ``id_list``; ``hits`` are every query's entries in query
    order; ``new`` those whose arXiv id no earlier sweep returned; ``watched_version`` is
    2610.02344's current version."""

    date: date
    out_dir: Path
    queries: tuple[Mapping[str, str], ...]
    counts: Mapping[str, int]
    xml_sha256: Mapping[str, str]
    hits: tuple[Hit, ...]
    new: tuple[Hit, ...]
    watched_version: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "queries", tuple(MappingProxyType(dict(q)) for q in self.queries))
        for name in ("counts", "xml_sha256"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in ("hits", "new"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


# --------------------------------------------------------------------------- the queries


def _utc_minute(now: datetime) -> str:
    if now.tzinfo is None:
        raise ValueError(f"now must carry a timezone (the windows are UTC), got {now!r}")
    return now.astimezone(UTC).strftime("%Y%m%d%H%M")


def queries(prev_date: date, now: datetime) -> list[dict[str, str]]:
    """q1-q8 as sent (module docstring): ``search_query`` is the full string, window included;
    ``window`` is its ``[A TO B]`` part (``""`` for an open query); ``max_results`` a string."""
    end = _utc_minute(now)
    if prev_date > now.astimezone(UTC).date():
        raise ValueError(f"the previous sweep's date {prev_date} is after now ({end} UTC)")
    windows = {
        "q2": (YEAR_2026, end),
        "q5": (YEAR_2026, end),
        "q6": Q6_WINDOW,
        "q8": (f"{prev_date - Q8_OVERLAP:%Y%m%d}0000", end),  # the announcement lag (R-T24c)
    }
    out = []
    for qid, base in QUERIES:
        window = f"[{windows[qid][0]} TO {windows[qid][1]}]" if qid in windows else ""
        out.append(
            {
                "id": qid,
                "search_query": f"{base} AND submittedDate:{window}" if window else base,
                "max_results": str(CAPPED.get(qid, MAX_RESULTS)),
                "window": window,
            }
        )
    return out


def api_url(query: Mapping[str, str]) -> str:
    """The Atom API request for one of ``queries()``'s dicts, newest first."""
    params = {
        "search_query": query["search_query"],
        "start": "0",
        "max_results": query["max_results"],
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    return f"{API_URL}?{urllib.parse.urlencode(params)}"


def id_list_url(arxiv_id: str = WATCHED_ID) -> str:
    return f"{API_URL}?{urllib.parse.urlencode({'id_list': arxiv_id})}"


def http_fetch(url: str, *, timeout_s: float = 60.0) -> bytes:
    """GET one arXiv Atom API URL (the only host this sends to) with a neutral User-Agent. The
    live path, used by the tools by hand; never by the tests (rulings §3). A connection error is
    urllib's ``OSError``; a dropped or malformed response (``http.client.HTTPException``, such as
    ``IncompleteRead``, which is not an ``OSError``) is re-raised as one, so the tools refuse it."""
    if not url.startswith(API_URL + "?"):
        raise ValueError(f"only the arXiv Atom API ({API_URL}) is fetched, not {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read()
    except http.client.HTTPException as e:
        raise OSError(f"{url}: a dropped or malformed HTTP response ({e!r})") from e


# --------------------------------------------------------------------------- parsing


def _feed(xml: bytes) -> ET.Element:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ValueError(f"not an Atom feed: {e}") from None
    if root.tag != f"{{{_ATOM}}}feed":
        raise ValueError(f"not an Atom feed: root element {root.tag!r}")
    return root


def parse_atom(xml: bytes) -> list[Hit]:
    """The entries of an arXiv Atom response, in feed order. An API error entry, or an entry id
    that is not an ``arxiv.org/abs/{id}v{n}`` URL, raises ``ValueError``."""
    hits = []
    for entry in _feed(xml).findall("a:entry", _NS):
        raw = (entry.findtext("a:id", "", _NS) or "").strip()
        if "/api/errors" in raw:
            summary = " ".join((entry.findtext("a:summary", "", _NS) or "").split())
            raise ValueError(f"arXiv API error: {summary or raw}")
        m = _ENTRY_ID_RE.match(raw)
        if m is None:
            raise ValueError(f"unexpected entry id {raw!r}")
        published = (entry.findtext("a:published", "", _NS) or "").strip()
        if not published:
            raise ValueError(f"{raw}: no <published> date")
        title = " ".join((entry.findtext("a:title", "", _NS) or "").split())
        submitted = datetime.fromisoformat(published).astimezone(UTC).date()
        hits.append(Hit(m["id"], int(m["v"]), title, submitted, ""))
    return hits


def atom_total(xml: bytes) -> int:
    """The response's ``opensearch:totalResults``: how many entries match, returned or not."""
    text = _feed(xml).findtext("os:totalResults", None, _NS)
    if text is None:
        raise ValueError("no opensearch:totalResults in the response")
    return int(text.strip())


def new_hits(prev: Sequence[Hit], cur: Sequence[Hit]) -> list[Hit]:
    """The hits of ``cur`` whose arXiv id is in no hit of ``prev``, first occurrence only, in
    ``cur``'s order. A new version of a paper already seen is not new: the paper was judged, and
    the watched paper's version is its own check (``ScoopSweep.watched_version``)."""
    seen = {h.arxiv_id for h in prev}
    out = []
    for h in cur:
        if h.arxiv_id not in seen:
            seen.add(h.arxiv_id)
            out.append(h)
    return out


# --------------------------------------------------------------------------- the record


def _hit_json(h: Hit) -> dict:
    return {**asdict(h), "submitted": h.submitted.isoformat()}


def _hit(obj: Mapping) -> Hit:
    return Hit(
        str(obj["arxiv_id"]),
        int(obj["version"]),
        str(obj["title"]),
        date.fromisoformat(obj["submitted"]),
        str(obj["query_id"]),
    )


def _sweep_json(s: ScoopSweep) -> dict:
    return {
        "date": s.date.isoformat(),
        "queries": [dict(q) for q in s.queries],
        "counts": dict(s.counts),
        "xml_sha256": dict(s.xml_sha256),
        "hits": [_hit_json(h) for h in s.hits],
        "new": [_hit_json(h) for h in s.new],
        "watched_version": s.watched_version,
    }


def read_sweep(path: Path) -> ScoopSweep:
    """The sweep in the dated directory ``path``, its XML files checked against their sha256."""
    path = Path(path)
    obj = json.loads((path / SWEEP_JSON).read_text(encoding="utf-8"))
    want = {"date", "queries", "counts", "xml_sha256", "hits", "new", "watched_version"}
    if set(obj) != want:
        raise ValueError(f"{path / SWEEP_JSON}: keys {sorted(obj)} != {sorted(want)}")
    if obj["date"] != path.name:
        raise ValueError(f"{path / SWEEP_JSON}: date {obj['date']} in directory {path.name}")
    for stem, sha in obj["xml_sha256"].items():
        xml = path / f"{stem}.xml"
        if hashlib.sha256(xml.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{xml}: its sha256 is not the one {SWEEP_JSON} recorded")
    return ScoopSweep(
        date=date.fromisoformat(obj["date"]),
        out_dir=path,
        queries=tuple(obj["queries"]),
        counts={k: int(v) for k, v in obj["counts"].items()},
        xml_sha256=obj["xml_sha256"],
        hits=tuple(_hit(h) for h in obj["hits"]),
        new=tuple(_hit(h) for h in obj["new"]),
        watched_version=int(obj["watched_version"]),
    )


def read_sweeps(scoop_root: Path) -> list[ScoopSweep]:
    """Every complete sweep under ``scoop_root`` (dated directories holding ``sweep.json``),
    oldest first; a missing root has none."""
    root = Path(scoop_root)
    if not root.is_dir():
        return []
    days = sorted(p for p in root.iterdir() if _DAY_RE.match(p.name) and (p / SWEEP_JSON).is_file())
    return [read_sweep(p) for p in days]


def latest_sweep(scoop_root: Path) -> ScoopSweep | None:
    sweeps = read_sweeps(scoop_root)
    return sweeps[-1] if sweeps else None


# --------------------------------------------------------------------------- the sweep


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sweep(
    out_dir: Path,
    *,
    fetch: Callable[[str], bytes],
    sleep_s: float = SLEEP_S,
    now: datetime | None = None,
) -> ScoopSweep:
    """Run q1-q8 and the 2610.02344 version check through ``fetch`` (URL -> response bytes) and
    record them under ``out_dir/{UTC date}/`` (module docstring). ``out_dir`` is the scoop root,
    ``results/scoop``. ``now`` defaults to the current UTC time; the tests pin it."""
    now = datetime.now(UTC) if now is None else now
    _utc_minute(now)  # refuses a naive datetime before anything is fetched
    day = now.astimezone(UTC).date()
    out_dir = Path(out_dir)
    final = out_dir / day.isoformat()
    if final.exists():
        raise FileExistsError(f"{final} exists: a sweep is written once per UTC date")
    earlier = read_sweeps(out_dir)
    if earlier and earlier[-1].date > day:
        raise ValueError(f"{earlier[-1].out_dir} is dated after now ({day}): check the clock")
    prev_date = earlier[-1].date if earlier else REVIEW1_DATE
    seen = [h for s in earlier for h in s.hits]

    partial = out_dir / f".{day.isoformat()}.partial"
    if partial.exists():
        shutil.rmtree(partial)  # an earlier attempt that died: nothing in it was published
    partial.mkdir(parents=True)
    qs = queries(prev_date, now)
    counts: dict[str, int] = {}
    shas: dict[str, str] = {}
    hits: list[Hit] = []
    for k, q in enumerate(qs):
        if k:
            time.sleep(sleep_s)
        qid, cap = q["id"], int(q["max_results"])
        xml = fetch(api_url(q))
        atomic_write_bytes(partial / f"{qid}.xml", xml)
        shas[qid] = _sha(xml)
        got = [replace(h, query_id=qid) for h in parse_atom(xml)]
        total = atom_total(xml)
        if qid not in CAPPED and total > cap:
            raise ValueError(
                f"{qid}: {total} entries reported, above max_results {cap}: the response is "
                "truncated (raise MAX_RESULTS)"
            )
        if len(got) != min(total, cap):
            raise ValueError(
                f"{qid}: {len(got)} entries returned, but totalResults {total} (max_results "
                f"{cap}): an incomplete response; run the sweep again"
            )
        counts[qid] = total
        hits += got
    time.sleep(sleep_s)
    xml = fetch(id_list_url())
    atomic_write_bytes(partial / f"{ID_LIST}.xml", xml)
    shas[ID_LIST] = _sha(xml)
    watched = parse_atom(xml)
    if [h.arxiv_id for h in watched] != [WATCHED_ID]:
        raise ValueError(
            f"the id_list check returned {[h.arxiv_id for h in watched]}, not [{WATCHED_ID!r}]"
        )
    result = ScoopSweep(
        date=day,
        out_dir=final,
        queries=tuple(qs),
        counts=counts,
        xml_sha256=shas,
        hits=tuple(hits),
        new=tuple(new_hits(seen, hits)),
        watched_version=watched[0].version,
    )
    atomic_write_json(partial / SWEEP_JSON, _sweep_json(result))
    partial.rename(final)
    return result
