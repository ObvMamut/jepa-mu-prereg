"""The scoop sweep: review 1's q1-q8 transcribed, Atom parsing, new hits, the sweep record (plan
Task 24; digest D G-17, §0 item 9; rulings §3).

No test here touches the network (rulings §3): ``sweep`` takes ``fetch`` as an argument, and every
test but ``test_scoop_live`` feeds it the fixture XML under ``tests/fixtures/scoop/``.
``test_scoop_live`` is marked ``network``, so ``make check`` deselects it; it is not run in
Phase 3.
"""

import hashlib
import http.client
import re
import urllib.parse
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from jepa_mu.analysis import scoop

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "tests" / "fixtures" / "scoop"
REVIEW_1 = REPO / "research" / "question" / "reviews" / "review-1-mu-preflight-gauge.md"
DRIVE = "Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures"
NOW = datetime(2026, 11, 19, 8, 30, tzinfo=UTC)

EMPTY = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">0</opensearch:totalResults>
</feed>
"""


def _fix(name: str) -> bytes:
    return (FIX / f"{name}.xml").read_bytes()


class FakeArxiv:
    """``fetch`` for ``sweep``: q8 -> q8.xml, the id_list check -> id_list.xml, every other
    query -> ``other`` (q1.xml by default). Records every URL it was asked for."""

    def __init__(self, other: bytes | None = None, overrides: dict[str, bytes] | None = None):
        self.other = _fix("q1") if other is None else other
        self.overrides = overrides or {}
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        assert url.startswith(scoop.API_URL + "?")
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        if "id_list" in qs:
            return _fix("id_list")
        sq = qs["search_query"][0]
        for prefix, data in self.overrides.items():
            if sq.startswith(prefix):
                return data
        return _fix("q8") if sq.startswith('all:"JEPA"') else self.other


# --------------------------------------------------------------------------- transcription


def test_queries_transcribed():
    """D G-17: the exact strings and windows for a fixed (prev_date, now)."""
    qs = scoop.queries(date(2026, 11, 12), NOW)
    end = "202611190830"
    assert qs == [
        {
            "id": "q1",
            "search_query": 'all:"stability ratio" AND all:"JEPA"',
            "max_results": "200",
            "window": "",
        },
        {
            "id": "q2",
            "search_query": (
                f'abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO {end}]'
            ),
            "max_results": "200",
            "window": f"[202601010000 TO {end}]",
        },
        {
            "id": "q3",
            "search_query": 'abs:"JEPA" AND abs:"transferability"',
            "max_results": "20",
            "window": "",
        },
        {
            "id": "q4",
            "search_query": 'abs:"joint-embedding" AND abs:"when pretraining helps"',
            "max_results": "200",
            "window": "",
        },
        {
            "id": "q5",
            "search_query": (
                f'abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO {end}]'
            ),
            "max_results": "200",
            "window": f"[202601010000 TO {end}]",
        },
        {
            "id": "q6",
            "search_query": (
                'abs:"JEPA" AND (abs:"time series" OR abs:"tabular") '
                "AND submittedDate:[202609010000 TO 202611302359]"
            ),
            "max_results": "200",
            "window": "[202609010000 TO 202611302359]",
        },
        {
            "id": "q7",
            "search_query": 'abs:"JEPA" AND abs:"predict" AND abs:"benefit"',
            "max_results": "30",
            "window": "",
        },
        {
            # R-T24c: 7 days before the previous sweep (2026-11-12), for the announcement lag
            "id": "q8",
            "search_query": f'all:"JEPA" AND submittedDate:[202611050000 TO {end}]',
            "max_results": "200",
            "window": f"[202611050000 TO {end}]",
        },
    ]
    # `now` in another zone is the same instant: the windows are UTC (arXiv's submittedDate is GMT)
    paris = NOW.astimezone(timezone(timedelta(hours=1)))
    assert scoop.queries(date(2026, 11, 12), paris) == qs
    with pytest.raises(ValueError, match="timezone"):
        scoop.queries(date(2026, 11, 12), NOW.replace(tzinfo=None))
    with pytest.raises(ValueError, match="after"):
        scoop.queries(date(2026, 11, 20), NOW)


def test_queries_match_review_1_verbatim():
    """'Confirm each string against review 1 before pinning it': the base strings are review 1's
    table cells, read from the review itself, in its order."""
    text = REVIEW_1.read_text(encoding="utf-8")
    table = text.split("## 1. Scooping", 1)[1].split("**2610.02344 version check", 1)[0]
    cells = re.findall(r"(?m)^\| `([^`]+)`", table)
    assert cells == [base for _, base in scoop.QUERIES]
    assert [qid for qid, _ in scoop.QUERIES] == [f"q{k}" for k in range(1, 9)]


def test_api_url():
    """Keyless public endpoint, sorted by submission date (newest first), nothing else."""
    q = scoop.queries(date(2026, 11, 12), NOW)[0]
    url = scoop.api_url(q)
    parts = urllib.parse.urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path) == ("https", "export.arxiv.org", "/api/query")
    assert urllib.parse.parse_qs(parts.query) == {
        "search_query": ['all:"stability ratio" AND all:"JEPA"'],
        "start": ["0"],
        "max_results": ["200"],
        "sortBy": ["submittedDate"],
        "sortOrder": ["descending"],
    }
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(scoop.id_list_url()).query) == {
        "id_list": ["2610.02344"]
    }
    with pytest.raises(ValueError, match="arXiv Atom API"):
        scoop.http_fetch("https://example.org/")


def test_http_fetch_user_agent_and_dropped_response(monkeypatch):
    """A neutral User-Agent (no project or user name); a dropped response (IncompleteRead, an
    ``http.client.HTTPException`` and not an ``OSError``) is re-raised as the ``OSError`` the
    tools refuse. ``urlopen`` is replaced: no network."""
    sent = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"<feed", 100)

    def urlopen(req, timeout):
        sent.append(req)
        return Resp()

    monkeypatch.setattr(scoop.urllib.request, "urlopen", urlopen)
    url = scoop.id_list_url()
    with pytest.raises(OSError, match="dropped or malformed"):
        scoop.http_fetch(url)
    (req,) = sent
    ua = req.get_header("User-agent")
    assert ua == "atom-client/1.0" == scoop.USER_AGENT
    assert "jepa" not in ua.lower() and "@" not in ua
    assert req.header_items() == [("User-agent", ua)]  # nothing else about the client is sent


# --------------------------------------------------------------------------- parsing


def test_parse_atom_fixture():
    assert scoop.parse_atom(_fix("q1")) == [
        scoop.Hit("2610.02344", 1, DRIVE, date(2026, 10, 1), "")
    ]
    assert scoop.atom_total(_fix("q1")) == 1
    # an https id, a v2, a wrapped title (whitespace normalized), published = first submission
    assert scoop.parse_atom(_fix("q8")) == [
        scoop.Hit(
            "2699.00003", 2, "Synthetic Fixture Entry C: A Revised Paper", date(2026, 11, 15), ""
        ),
        scoop.Hit(
            "2699.00002",
            1,
            "Synthetic Fixture Entry B, With a Title That Wraps Over Two Lines",
            date(2026, 11, 14),
            "",
        ),
        scoop.Hit("2610.02344", 1, DRIVE, date(2026, 10, 1), ""),
    ]
    assert scoop.atom_total(_fix("q8")) == 3
    assert scoop.parse_atom(_fix("id_list")) == [
        scoop.Hit("2610.02344", 1, DRIVE, date(2026, 10, 1), "")
    ]
    assert scoop.parse_atom(EMPTY) == [] and scoop.atom_total(EMPTY) == 0


def test_parse_atom_refuses_errors_and_non_feeds():
    error = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_2610.0234x</id>
    <title>Error</title>
    <summary>incorrect id format for 2610.0234x</summary>
  </entry>
</feed>
"""
    with pytest.raises(ValueError, match="incorrect id format"):
        scoop.parse_atom(error)
    with pytest.raises(ValueError, match="not an Atom feed"):
        scoop.parse_atom(b"<html><body>rate limited</body></html>")
    with pytest.raises(ValueError, match="totalResults"):
        scoop.atom_total(b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>')


def test_new_hits():
    """New = an arXiv id no earlier hit has, first occurrence kept, in the current order; a new
    version of a known paper is not a new hit (the watched paper's version is its own check)."""
    a = scoop.Hit("2699.00001", 1, "A", date(2026, 11, 1), "q8")
    b = scoop.Hit("2699.00002", 1, "B", date(2026, 11, 2), "q8")
    b2 = scoop.Hit("2699.00002", 2, "B", date(2026, 11, 2), "q3")
    c = scoop.Hit("2699.00003", 1, "C", date(2026, 11, 3), "q1")
    c8 = scoop.Hit("2699.00003", 1, "C", date(2026, 11, 3), "q8")
    d = scoop.Hit("2699.00004", 1, "D", date(2026, 11, 4), "q8")
    assert scoop.new_hits([a, b], [b2, c, c8, d]) == [c, d]
    assert scoop.new_hits([], [c, c8]) == [c]
    assert scoop.new_hits([a, b, c, d], [a, b2, c8, d]) == []


# --------------------------------------------------------------------------- the sweep


def test_sweep_on_fixtures(tmp_path):
    """Raw XML + sha256 under results/scoop/{date}/, the id_list version check, counts and new
    hits; the record reads back exactly; a second sweep the same day is refused."""
    fake = FakeArxiv()
    out = tmp_path / "scoop"
    s = scoop.sweep(out, fetch=fake, sleep_s=0.0, now=NOW)
    day = out / "2026-11-19"
    assert s.date == date(2026, 11, 19) and s.out_dir == day
    assert len(fake.urls) == 9  # q1-q8, then the id_list check
    assert "id_list=2610.02344" in fake.urls[-1]
    names = [f"q{k}" for k in range(1, 9)] + ["id_list"]
    assert sorted(p.name for p in day.iterdir()) == sorted(
        [f"{n}.xml" for n in names] + ["sweep.json"]
    )
    for n in names:
        served = _fix(n if n in ("q8", "id_list") else "q1")
        assert (day / f"{n}.xml").read_bytes() == served  # the raw response, byte for byte
        assert s.xml_sha256[n] == hashlib.sha256(served).hexdigest()
    # no earlier sweep: q8's window starts 7 days before review 1's sweep (2026-11-09)
    assert (
        s.queries[7]["search_query"]
        == 'all:"JEPA" AND submittedDate:[202611020000 TO 202611190830]'
    )
    assert s.queries == tuple(scoop.queries(scoop.REVIEW1_DATE, NOW))
    assert s.counts == {**{f"q{k}": 1 for k in range(1, 8)}, "q8": 3}
    assert len(s.hits) == 7 + 3 and {h.query_id for h in s.hits} == {f"q{k}" for k in range(1, 9)}
    assert [h.arxiv_id for h in s.new] == ["2610.02344", "2699.00003", "2699.00002"]
    assert s.new[0].query_id == "q1"
    assert s.watched_version == 1
    assert scoop.read_sweep(day) == s
    assert scoop.latest_sweep(out) == s
    with pytest.raises(FileExistsError, match="2026-11-19"):
        scoop.sweep(out, fetch=FakeArxiv(), sleep_s=0.0, now=NOW)

    # A week later: q8 starts 7 days before the previous sweep, nothing seen before is new.
    later = datetime(2026, 11, 26, 9, 0, tzinfo=UTC)
    s2 = scoop.sweep(out, fetch=FakeArxiv(), sleep_s=0.0, now=later)
    assert s2.queries[7]["window"] == "[202611120000 TO 202611260900]"
    assert s2.new == ()
    assert scoop.latest_sweep(out) == s2
    assert [x.date for x in scoop.read_sweeps(out)] == [date(2026, 11, 19), date(2026, 11, 26)]


def _atom(entries: list[tuple[str, str, date]]) -> bytes:
    """An Atom feed of ``(id with version, title, v1 submitted date)`` entries."""
    body = "".join(
        f"<entry><id>http://arxiv.org/abs/{i}</id><published>{d}T12:00:00Z</published>"
        f"<title>{t}</title></entry>"
        for i, t, d in entries
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">'
        '<opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        f"{len(entries)}</opensearch:totalResults>{body}</feed>"
    ).encode()


class LaggedArxiv(FakeArxiv):
    """q8 as arXiv serves it: the papers of ``CATALOG`` whose v1 ``submittedDate`` lies in the
    query's window and that are announced by ``now``; every other query is empty."""

    # (id, title, v1 submitted, announced): B is submitted on a Friday, announced the Tuesday after
    CATALOG = (
        ("2699.00011v1", "Paper A, announced the next day", date(2026, 11, 10), date(2026, 11, 11)),
        ("2699.00012v1", "Paper B, submitted on a Friday", date(2026, 11, 13), date(2026, 11, 17)),
    )

    def __init__(self, now: datetime):
        super().__init__(other=EMPTY)
        self.now = now

    def __call__(self, url: str) -> bytes:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        sq = qs.get("search_query", [""])[0]
        if not sq.startswith('all:"JEPA"'):
            return super().__call__(url)
        self.urls.append(url)
        lo, hi = re.search(r"submittedDate:\[(\d{12}) TO (\d{12})\]", sq).groups()
        hits = [
            (i, t, sub)
            for i, t, sub, announced in self.CATALOG
            if lo <= f"{sub:%Y%m%d}0000" <= hi and announced <= self.now.date()
        ]
        return _atom(sorted(hits, key=lambda h: h[2], reverse=True))


def test_q8_overlap_catches_the_announcement_lag(tmp_path):
    """R-T24c: arXiv filters by v1 submittedDate but lists a paper only once it is announced. B is
    submitted on Friday 11-13, before Monday's sweep (11-16), and announced on Tuesday 11-17, so
    Monday's sweep cannot see it. A window starting at Monday's date would miss it for good; q8
    starts 7 days earlier, so the next sweep finds it, and A, seen on Monday, is deduped."""
    out = tmp_path / "scoop"
    monday = datetime(2026, 11, 16, 8, 0, tzinfo=UTC)
    s1 = scoop.sweep(out, fetch=LaggedArxiv(monday), sleep_s=0.0, now=monday)
    assert [h.arxiv_id for h in s1.hits if h.query_id == "q8"] == ["2699.00011"]

    nxt = datetime(2026, 11, 23, 8, 0, tzinfo=UTC)
    s2 = scoop.sweep(out, fetch=LaggedArxiv(nxt), sleep_s=0.0, now=nxt)
    assert s2.queries[7]["window"] == "[202611090000 TO 202611230800]"
    assert [h.arxiv_id for h in s2.hits if h.query_id == "q8"] == ["2699.00012", "2699.00011"]
    assert [h.arxiv_id for h in s2.new] == ["2699.00012"]  # A was Monday's: not new again
    # the literal G-17 window, from Monday's date, excludes B's submission date
    assert f"{LaggedArxiv.CATALOG[1][2]:%Y%m%d}0000" < f"{s1.date:%Y%m%d}0000"


def test_sweep_refuses_incomplete_responses(tmp_path):
    """A response with fewer entries than it reports, or an uncapped query with more hits than
    max_results, is refused (a scoop must not be missed silently); nothing is published under the
    date, and a later run starts clean."""
    short = _fix("q8").replace(b">3</opensearch:totalResults>", b">4</opensearch:totalResults>")
    out = tmp_path / "scoop"
    with pytest.raises(ValueError, match=r"q8: 3 entries .* totalResults 4"):
        scoop.sweep(out, fetch=FakeArxiv(overrides={'all:"JEPA"': short}), sleep_s=0.0, now=NOW)
    assert not (out / "2026-11-19").exists() and scoop.latest_sweep(out) is None
    over = _fix("q1").replace(b">1</opensearch:totalResults>", b">201</opensearch:totalResults>")
    with pytest.raises(ValueError, match="q1: 201 entries reported"):
        scoop.sweep(out, fetch=FakeArxiv(other=over), sleep_s=0.0, now=NOW)
    # q3 is capped at 20 by design ("20 newest"): 25 reported is fine, but then 20 entries must
    # come back; 1 is an incomplete response
    capped = _fix("q1").replace(b">1</opensearch:totalResults>", b">25</opensearch:totalResults>")
    with pytest.raises(ValueError, match=r"q3: 1 entries .* totalResults 25"):
        scoop.sweep(
            out,
            fetch=FakeArxiv(overrides={'abs:"JEPA" AND abs:"transferability"': capped}),
            sleep_s=0.0,
            now=NOW,
        )
    s = scoop.sweep(out, fetch=FakeArxiv(), sleep_s=0.0, now=NOW)
    assert scoop.latest_sweep(out) == s


def test_sweep_refuses_a_wrong_watched_entry(tmp_path):
    class WrongWatch(FakeArxiv):
        def __call__(self, url):
            data = super().__call__(url)
            return _fix("q8") if "id_list" in url else data

    with pytest.raises(ValueError, match="2610.02344"):
        scoop.sweep(tmp_path / "scoop", fetch=WrongWatch(), sleep_s=0.0, now=NOW)


def test_read_sweep_checks_the_xml(tmp_path):
    s = scoop.sweep(tmp_path / "scoop", fetch=FakeArxiv(), sleep_s=0.0, now=NOW)
    (s.out_dir / "q4.xml").write_bytes(EMPTY)
    with pytest.raises(ValueError, match="q4.xml"):
        scoop.read_sweep(s.out_dir)


@pytest.mark.network
def test_scoop_live(tmp_path):
    """The live sweep (9 requests, 3 s apart, to the free arXiv API). Deselected by default and
    never run in Phase 3 (rulings §3)."""
    s = scoop.sweep(tmp_path / "scoop", fetch=scoop.http_fetch)
    assert s.watched_version >= 1
    assert set(s.counts) == {f"q{k}" for k in range(1, 9)}
