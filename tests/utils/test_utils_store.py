import subprocess
import sys
from pathlib import Path

import pytest

from jepa_mu.utils.store import DuplicateKeyError, LockedCsv

COLS = ["row_id", "category", "gpu_h", "timestamp_utc"]


def make(tmp_path: Path) -> LockedCsv:
    return LockedCsv(tmp_path / "budget.csv", COLS, key=["row_id"])


def row(i, gpu_h=1.5, ts="2026-11-19T00:00:00.000Z"):
    return {"row_id": i, "category": "smoke", "gpu_h": gpu_h, "timestamp_utc": ts}


def test_lockedcsv_dedupe(tmp_path):
    s = make(tmp_path)
    assert s.append([row("a"), row("b")]) == 2
    assert s.append([row("a", ts="2026-11-19T09:09:09.999Z")]) == 0  # only the timestamp differs
    with pytest.raises(DuplicateKeyError):
        s.append([row("a", gpu_h=2.5)])
    assert [r["row_id"] for r in s.read()] == ["a", "b"]
    assert s.path.read_bytes().count(b"row_id,category") == 1


def test_lockedcsv_batch_is_all_or_nothing(tmp_path):
    s = make(tmp_path)
    s.append([row("a")])
    with pytest.raises(DuplicateKeyError):
        s.append([row("new"), row("a", gpu_h=9.0)])
    assert [r["row_id"] for r in s.read()] == ["a"]
    assert s.append([row("n"), row("n"), row("a")]) == 1  # in-batch repeat is also skipped


def test_lockedcsv_validates_rows_and_header(tmp_path):
    s = make(tmp_path)
    with pytest.raises(ValueError):
        s.append([{"row_id": "x"}])
    s.append([row("a")])
    with pytest.raises(ValueError):
        LockedCsv(s.path, ["row_id", "other"], key=["row_id"]).append([{"row_id": 1, "other": 2}])
    with pytest.raises(ValueError):
        LockedCsv(s.path, COLS, key=["nope"])
    assert make(tmp_path).read() == s.read()
    assert LockedCsv(tmp_path / "none.csv", COLS, key=["row_id"]).read() == []


def test_lockedcsv_composite_key(tmp_path):
    s = LockedCsv(tmp_path / "r.csv", ["run", "metric", "v"], key=["run", "metric"])
    assert (
        s.append([{"run": "r1", "metric": "top1", "v": 1}, {"run": "r1", "metric": "mrr", "v": 2}])
        == 2
    )
    assert s.append([{"run": "r1", "metric": "top1", "v": 1}]) == 0
    with pytest.raises(DuplicateKeyError):
        s.append([{"run": "r1", "metric": "top1", "v": 3}])


def test_lockedcsv_torn_tail(tmp_path):
    s = make(tmp_path)
    s.append([row("a")])
    with open(s.path, "ab") as f:
        f.write(b"b,smoke,1.")  # crashed mid-row
    assert [r["row_id"] for r in s.read()] == ["a"]  # read ignores it
    assert s.append([row("b")]) == 1  # cut first, then appended
    assert s.path.read_bytes().endswith(b"\nb,smoke,1.5,2026-11-19T00:00:00.000Z\n")
    assert [r["row_id"] for r in s.read()] == ["a", "b"]


_CHILD = """
import sys
from jepa_mu.utils.store import LockedCsv
path, tag = sys.argv[1], sys.argv[2]
s = LockedCsv(path, ["row_id", "category", "gpu_h", "timestamp_utc"], key=["row_id"])
for i in range(50):
    assert s.append([{"row_id": f"{tag}-{i}", "category": "c", "gpu_h": i / 8, "timestamp_utc": "t"}]) == 1
"""


def test_lockedcsv_concurrent(tmp_path):
    path = tmp_path / "budget.csv"
    procs = [
        subprocess.Popen(
            [sys.executable, "-I", "-c", _CHILD, str(path), tag], stderr=subprocess.PIPE
        )
        for tag in ("p", "q")
    ]
    for p in procs:
        _, err = p.communicate(timeout=120)
        assert p.returncode == 0, err.decode()
    lines = path.read_bytes().splitlines()
    assert len(lines) == 101 and lines[0] == b"row_id,category,gpu_h,timestamp_utc"
    assert sum(ln.startswith(b"row_id,") for ln in lines) == 1
    rows = LockedCsv(path, COLS, key=["row_id"]).read()
    assert len(rows) == 100 and len({r["row_id"] for r in rows}) == 100
    assert all(len(ln.split(b",")) == 4 for ln in lines)


_OVERLAP_CHILD = """
import sys
from jepa_mu.utils.store import DuplicateKeyError, LockedCsv
path, tag, mode = sys.argv[1], sys.argv[2], sys.argv[3]
s = LockedCsv(path, ["row_id", "category", "gpu_h", "timestamp_utc"], key=["row_id"])
rows = [
    {
        "row_id": f"k{i}",
        "category": "c",
        "gpu_h": i / 8 if mode == "same" or tag == "p" else i / 8 + 1,
        "timestamp_utc": f"ts-{tag}",
    }
    for i in range(50)
]
try:
    s.append(rows)
except DuplicateKeyError:
    sys.exit(7)
"""


def _run_overlap(path, mode):
    procs = [
        subprocess.Popen(
            [sys.executable, "-I", "-c", _OVERLAP_CHILD, str(path), tag, mode],
            stderr=subprocess.PIPE,
        )
        for tag in ("p", "q")
    ]
    codes = []
    for p in procs:
        _, err = p.communicate(timeout=120)
        assert p.returncode in (0, 7), err.decode()
        codes.append(p.returncode)
    return codes


def test_lockedcsv_concurrent_overlapping_identical(tmp_path):
    path = tmp_path / "budget.csv"
    assert _run_overlap(path, "same") == [0, 0]  # identical except timestamp: both succeed
    rows = LockedCsv(path, COLS, key=["row_id"]).read()
    assert len(rows) == 50 and len({r["row_id"] for r in rows}) == 50


def test_lockedcsv_concurrent_overlapping_conflict(tmp_path):
    path = tmp_path / "budget.csv"
    assert sorted(_run_overlap(path, "differ")) == [0, 7]  # exactly one side loses the race
    rows = LockedCsv(path, COLS, key=["row_id"]).read()
    assert len(rows) == 50  # the loser's batch wrote nothing
    assert len({r["gpu_h"] for r in rows}) == 50
