import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jepa_mu.utils import log as logmod
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.log import (
    EVENT_KINDS,
    CsvLog,
    JsonlLog,
    atomic_write_json,
    event,
    jsonable,
    repair_tail,
    utc_now,
)


def test_utc_now_format():
    s = utc_now()
    assert len(s) == 24 and s.endswith("Z") and s[10] == "T" and s[19] == "."


def test_csvlog_header_and_flush(tmp_path):
    p = tmp_path / "train_log.csv"
    log = CsvLog(p, ["epoch", "loss", "note"])
    log.append({"epoch": 1, "loss": 0.5, "note": "a"})
    # bytes are on disk before any close: read through a fresh fd while `log` is still alive
    assert p.read_bytes() == b"epoch,loss,note\n1,0.5,a\n"
    CsvLog(p, ["epoch", "loss", "note"]).append({"epoch": 2, "loss": 0.25, "note": ""})
    assert p.read_bytes().count(b"epoch,loss,note") == 1  # header written once
    assert [r["epoch"] for r in log.rows()] == ["1", "2"]
    with pytest.raises(ValueError):
        CsvLog(p, ["epoch", "loss", "other"])


def test_csvlog_append_rules(tmp_path):
    log = CsvLog(tmp_path / "t.csv", ["a", "b", "c", "d"])
    log.append({"a": float("nan"), "b": None, "c": np.float64(1.5), "d": 0.1})
    assert log.rows() == [{"a": "", "b": "", "c": "1.5", "d": "0.1"}]
    with pytest.raises(ValueError):
        log.append({"a": 1, "b": 2, "c": 3})  # missing d
    with pytest.raises(ValueError):
        log.append({"a": 1, "b": 2, "c": 3, "d": 4, "e": 5})  # extra key
    with pytest.raises(ValueError):
        log.append({"a": "x\ny", "b": 1, "c": 1, "d": 1})  # newline would break line == row
    assert len(log.rows()) == 1


def test_csvlog_one_write_per_row(tmp_path, monkeypatch):
    log = CsvLog(tmp_path / "t.csv", ["a", "b"])
    calls = []
    real = os.write
    monkeypatch.setattr(
        os, "write", lambda fd, data: (calls.append(bytes(data)), real(fd, data))[1]
    )
    log.append({"a": 1, "b": "x,y"})
    assert calls == [b'1,"x,y"\n']
    assert log.rows() == [{"a": "1", "b": "x,y"}]


def test_repair_tail(tmp_path):
    p = tmp_path / "f.csv"
    p.write_bytes(b"a,b\n1,2\n3,")
    assert repair_tail(p) == 2
    assert p.read_bytes() == b"a,b\n1,2\n"
    assert repair_tail(p) == 0
    p.write_bytes(b"no newline at all")
    assert repair_tail(p) == 17 and p.read_bytes() == b""
    assert repair_tail(tmp_path / "missing") == 0


def test_csvlog_repairs_torn_tail_on_open(tmp_path):
    p = tmp_path / "t.csv"
    p.write_bytes(b"a,b\n1,2\n3,")
    log = CsvLog(p, ["a", "b"])
    assert log.rows() == [{"a": "1", "b": "2"}]
    log.append({"a": 4, "b": 5})
    assert p.read_bytes() == b"a,b\n1,2\n4,5\n"


def test_rewind(tmp_path):
    p = tmp_path / "t.csv"
    log = CsvLog(p, ["epoch", "loss"])
    for e in range(1, 6):
        log.append({"epoch": e, "loss": e / 10})
    assert log.rewind(lambda r: int(r["epoch"]) <= 3) == 2
    assert [r["epoch"] for r in log.rows()] == ["1", "2", "3"]
    assert p.read_bytes().startswith(b"epoch,loss\n")
    assert [q.name for q in tmp_path.iterdir()] == ["t.csv"]  # no temp file left
    assert log.rewind(lambda r: True) == 0
    log.append({"epoch": 4, "loss": 0.4})  # appendable after a rewind
    assert len(log.rows()) == 4


def test_jsonable_nonfinite():
    out = jsonable({"a": float("nan"), "b": 1.0})
    assert out == {"a": None, "b": 1.0, "nonfinite": ["a"]}
    canonical_json(out)  # does not raise
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})


def test_jsonable_nested_and_types():
    obj = {
        "z": {"inf": float("inf"), "ok": np.float32(0.5)},
        "l": [1.0, float("-inf"), (np.int64(3), np.bool_(True))],
        "arr": np.array([1.0, float("nan")]),
        "p": Path("/x/y"),
        "n": np.int64(7),
        "s": {"b", "a"},
        "nonfinite": ["pre"],
    }
    out = jsonable(obj)
    assert out["nonfinite"] == ["arr.1", "l.1", "pre", "z.inf"]
    assert out["z"] == {"inf": None, "ok": 0.5}
    assert out["l"] == [1.0, None, [3, True]]
    assert out["arr"] == [1.0, None]
    assert out["p"] == "/x/y" and out["n"] == 7 and out["s"] == ["a", "b"]
    assert type(out["n"]) is int and type(out["z"]["ok"]) is float
    canonical_json(out)
    assert "nonfinite" not in jsonable({"a": 1})
    assert jsonable([float("nan")]) == [None]


def test_atomic_write_json(tmp_path, monkeypatch):
    p = tmp_path / "status.json"
    replaced, synced = [], []
    real_replace, real_fsync = os.replace, os.fsync
    monkeypatch.setattr(
        os, "replace", lambda a, b: (replaced.append((a, b)), real_replace(a, b))[1]
    )
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    obj = {"b": float("nan"), "a": [1, 2], "path": tmp_path}
    atomic_write_json(p, obj)
    assert p.read_text() == canonical_json(jsonable(obj))
    assert len(replaced) == 1 and replaced[0][1] == p
    assert len(synced) >= 2  # the file and the directory
    assert [q.name for q in tmp_path.iterdir()] == ["status.json"]
    atomic_write_json(p, {"x": 1})  # overwrite
    assert p.read_text() == '{"x":1}\n'


def test_atomic_write_cleans_tmp_on_failure(tmp_path, monkeypatch):
    def boom(a, b):
        raise OSError("nope")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        logmod.atomic_write_bytes(tmp_path / "f", b"x")
    assert list(tmp_path.iterdir()) == []


def test_jsonl_roundtrip_and_rewind(tmp_path):
    p = tmp_path / "m.jsonl"
    log = JsonlLog(p)
    assert log.rows() == []
    for s in range(1, 6):
        log.append({"step": s, "v": float("nan") if s == 2 else s * 0.5})
    rows = log.rows()
    assert rows[1] == {"step": 2, "v": None, "nonfinite": ["v"]}
    assert p.read_bytes().count(b"\n") == 5
    assert log.rewind(lambda r: r["step"] <= 3) == 2
    assert [r["step"] for r in log.rows()] == [1, 2, 3]
    assert [q.name for q in tmp_path.iterdir()] == ["m.jsonl"]
    log.append({"step": 4})
    assert len(log.rows()) == 4


def test_jsonl_repairs_torn_tail(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_bytes(b'{"a":1}\n{"a":2')
    log = JsonlLog(p)
    assert log.rows() == [{"a": 1}]
    log.append({"a": 3})
    assert p.read_bytes() == b'{"a":1}\n{"a":3}\n'


def test_event_appends(tmp_path):
    event(tmp_path, "oom", "trainer", step=3, loss=float("nan"))
    event(tmp_path, "note", "queue", msg="hi")
    rows = [json.loads(ln) for ln in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["oom", "note"]
    assert rows[0]["source"] == "trainer" and rows[0]["loss"] is None
    assert rows[0]["nonfinite"] == ["loss"]
    assert rows[0]["ts_utc"].endswith("Z")


def test_event_unknown_kind(tmp_path):
    with pytest.raises(ValueError):
        event(tmp_path, "bogus", "x")
    assert not (tmp_path / "events.jsonl").exists()
    with pytest.raises(ValueError):
        event(tmp_path, "note", "x", ts_utc="mine")


def test_event_kinds_closed_set():
    assert len(EVENT_KINDS) == 22 and {"heartbeat_gap", "gc", "note"} <= EVENT_KINDS


def test_event_cuts_torn_tail(tmp_path):
    p = tmp_path / "events.jsonl"
    event(tmp_path, "note", "a", n=1)
    with open(p, "ab") as f:
        f.write(b'{"kind":"note","sou')  # a writer crashed mid-line
    event(tmp_path, "oom", "b", n=2)
    rows = JsonlLog(p).rows()  # parses cleanly: no garbage line
    assert [r["n"] for r in rows] == [1, 2]
    assert rows[-1]["kind"] == "oom"
    assert b'"note","sou' not in p.read_bytes()  # the partial line is gone
    assert p.read_bytes().endswith(b"\n")


def test_jsonl_append_cuts_torn_tail_itself(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_bytes(b'{"a":')  # torn, no newline anywhere
    log = JsonlLog(p)
    log.append({"a": 1})
    with open(p, "ab") as f:
        f.write(b'{"a":2')  # torn after the constructor ran: append itself must repair
    log.append({"a": 3})
    assert p.read_bytes() == b'{"a":1}\n{"a":3}\n'


_EVENT_CHILD = """
import sys
from pathlib import Path
from jepa_mu.utils.log import event
d, tag = Path(sys.argv[1]), sys.argv[2]
for i in range(50):
    event(d, "note", tag, i=i)
"""


def test_event_concurrent_writers(tmp_path):
    procs = [
        subprocess.Popen(
            [sys.executable, "-I", "-c", _EVENT_CHILD, str(tmp_path), tag], stderr=subprocess.PIPE
        )
        for tag in ("p", "q")
    ]
    for p in procs:
        _, err = p.communicate(timeout=120)
        assert p.returncode == 0, err.decode()
    rows = JsonlLog(tmp_path / "events.jsonl").rows()
    assert len(rows) == 100
    for tag in ("p", "q"):
        assert [r["i"] for r in rows if r["source"] == tag] == list(range(50))
