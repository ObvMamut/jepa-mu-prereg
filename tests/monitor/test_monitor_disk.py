"""Disk watchdog levels, project usage and the Phase-2 GC plan (plan Task 12; digest 06 §1.4, D12).

On this laptop the free-space rule is inert (≈ 450 GB free) and the 60 GB project cap binds, so
every level test injects ``free``/``usage`` instead of reading the real disk.
"""

import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from jepa_mu.monitor.disk import (
    FREE_HALT_B,
    FREE_WARN_B,
    USAGE_DIRS,
    USAGE_HALT_B,
    USAGE_WARN_B,
    DiskState,
    check,
    free_bytes,
    gc_apply,
    gc_plan,
    usage_bytes,
)

REPO = Path(__file__).resolve().parents[2]


def test_thresholds_pinned():
    assert (FREE_WARN_B, FREE_HALT_B) == (20 * 10**9, 10 * 10**9)  # 06:686-687, GB = 10^9
    assert (USAGE_WARN_B, USAGE_HALT_B) == (50 * 10**9, 58 * 10**9)  # D12, against the 60 GB cap
    assert USAGE_DIRS == ("data", "runs", "results")


@pytest.mark.parametrize(
    ("free_b", "usage_b", "level"),
    [
        (9e9, 1e9, "halt"),
        (15e9, 1e9, "warn"),
        (450e9, 58.1e9, "halt"),
        (450e9, 51e9, "warn"),
        (450e9, 11.4e9, "ok"),
        (9e9, 58.1e9, "halt"),
        (15e9, 58.1e9, "halt"),
        (20e9, 50e9, "ok"),  # thresholds are strict: exactly at a threshold is not past it
    ],
)
def test_disk_levels(tmp_path, free_b, usage_b, level):
    seen = {}

    def free(path):
        seen["free"] = path
        return int(free_b)

    def usage(root):
        seen["usage"] = root
        return int(usage_b)

    state = check(tmp_path, free=free, usage=usage)
    assert isinstance(state, DiskState)
    assert (state.level, state.free_b, state.usage_b) == (level, int(free_b), int(usage_b))
    assert seen == {"free": tmp_path, "usage": tmp_path}
    assert state.detail and "\n" not in state.detail


def test_free_bytes(tmp_path):
    st = os.statvfs(tmp_path)
    assert free_bytes(tmp_path) == st.f_bavail * st.f_frsize > 0


def _blocks(*paths: Path) -> int:
    return sum(os.lstat(p).st_blocks * 512 for p in paths)


def test_usage_bytes(tmp_path):
    root = tmp_path / "repo"
    big = tmp_path / "outside" / "big.bin"
    big.parent.mkdir(parents=True)
    big.write_bytes(os.urandom(1 << 20))

    a = root / "data" / "raw" / "a.bin"
    a.parent.mkdir(parents=True)
    a.write_bytes(os.urandom(100_000))
    hard = root / "data" / "a-hardlink.bin"
    os.link(a, hard)  # counted once, like du
    link = root / "data" / "big-link"
    link.symlink_to(big)  # never followed
    r = root / "results" / "x.csv"
    r.parent.mkdir(parents=True)
    r.write_bytes(b"a,b\n" * 1000)
    other = root / "src" / "ignored.bin"  # not a usage dir
    other.parent.mkdir(parents=True)
    other.write_bytes(os.urandom(200_000))
    # runs/ is absent: it counts as 0, not an error

    want = _blocks(root / "data", root / "data" / "raw", a, link, root / "results", r)
    assert usage_bytes(root) == want
    assert usage_bytes(root) < _blocks(big)  # the 1 MiB symlink target is not counted
    assert usage_bytes(root, dirs=("src",)) == _blocks(root / "src", other)
    assert usage_bytes(root, dirs=("runs",)) == 0


def test_usage_follows_a_top_level_symlink(tmp_path):
    """``data`` moved to another disk and symlinked back still counts against the 60 GB cap."""
    root = tmp_path / "repo"
    root.mkdir()
    target = tmp_path / "elsewhere" / "data"
    f = target / "raw" / "a.bin"
    f.parent.mkdir(parents=True)
    f.write_bytes(os.urandom(300_000))
    (root / "data").symlink_to(target, target_is_directory=True)
    (root / "results").symlink_to(target, target_is_directory=True)  # same tree: counted once
    assert usage_bytes(root) == _blocks(target, target / "raw", f) > 300_000


def test_usage_skips_entries_that_vanish(tmp_path, monkeypatch):
    """A file deleted between listing and stat, and a directory deleted before it is listed, are
    skipped rather than crashing the watchdog (training rotates checkpoints while it runs)."""
    root = tmp_path / "repo"
    keep = root / "runs" / "r1" / "keep.bin"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(os.urandom(50_000))
    gone = root / "runs" / "r1" / "gone.tmp.pt"
    gone.write_bytes(os.urandom(50_000))
    vanish = root / "runs" / "r2"
    (vanish / "sub").mkdir(parents=True)
    (vanish / "sub" / "x.bin").write_bytes(b"x" * 4096)

    real_scandir = os.scandir

    def flaky(path):
        if isinstance(path, int):  # shutil.rmtree's own fd-based walk
            return real_scandir(path)
        if Path(path) == vanish / "sub":
            shutil.rmtree(vanish)  # gone before it is listed
        with real_scandir(path) as it:
            entries = list(it)
        if Path(path) == keep.parent:
            gone.unlink()  # listed, then gone before stat
        return entries

    monkeypatch.setattr(os, "scandir", flaky)
    got = usage_bytes(root)
    monkeypatch.undo()
    assert not gone.exists() and not vanish.exists()
    assert got >= _blocks(keep) > 0


# --------------------------------------------------------------------------- GC


def _run(root: Path, name: str, state: str | None, files=("last.pt", "prev.pt", "best.pt")):
    run = root / name
    (run / "ckpt").mkdir(parents=True)
    for f in files:
        (run / "ckpt" / f).write_bytes(b"x" * 64)
    (run / "train_log.csv").write_text("epoch\n1\n", encoding="utf-8")
    if state is not None:
        (run / "status.json").write_text(json.dumps({"state": state}), encoding="utf-8")
    return run


def test_gc_plan(tmp_path):
    done = _run(tmp_path, "p1-forda-b1-jepa-s0", "done")
    assert gc_plan(done) == [done / "ckpt" / "prev.pt"]
    for state in ("queued", "running", "interrupted", "evaluating", "blocked", "failed", "gc"):
        assert gc_plan(_run(tmp_path, f"p1-forda-b1-sup-s0-{state}", state)) == []
    assert gc_plan(_run(tmp_path, "no-status", None)) == []
    assert gc_plan(_run(tmp_path, "done-no-prev", "done", files=("last.pt", "best.pt"))) == []
    # a failed attempt's directory is evidence (05:134-136): never collected
    assert gc_plan(_run(tmp_path, "p1-forda-b1-jepa-s1.failed.1", "done")) == []

    bad = _run(tmp_path, "corrupt", None)
    (bad / "status.json").write_text("{torn", encoding="utf-8")
    with pytest.raises(ValueError):
        gc_plan(bad)


def test_gc_apply(tmp_path):
    run = _run(tmp_path, "p1-forda-b1-jepa-s0", "done")
    with pytest.raises(ValueError):
        gc_apply([run / "ckpt" / "best.pt"], run)  # weights files are never deleted
    with pytest.raises(ValueError):
        gc_apply([tmp_path / "elsewhere.pt"], run)  # outside the run
    assert (run / "ckpt" / "best.pt").exists()

    gc_apply(gc_plan(run), run)
    assert sorted(p.name for p in (run / "ckpt").iterdir()) == ["best.pt", "last.pt"]
    (ev,) = [json.loads(ln) for ln in (run / "events.jsonl").read_text().splitlines()]
    assert ev["kind"] == "gc" and ev["paths"] == ["ckpt/prev.pt"] and ev["bytes"] == 64
    assert gc_plan(run) == []
    gc_apply([], run)  # nothing to do: no event
    assert len((run / "events.jsonl").read_text().splitlines()) == 1


def _load_gc_tool():
    spec = importlib.util.spec_from_file_location("tool_gc", REPO / "tools" / "gc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gc_tool_dry_run_then_apply(tmp_path, capsys):
    tool = _load_gc_tool()
    runs = tmp_path / "runs"
    done = _run(runs, "p1-forda-b1-jepa-s0", "done")
    running = _run(runs, "p1-forda-b1-sup-s0", "running")

    assert tool.main(["--runs-root", str(runs)]) == 0  # --dry-run is the default
    out = capsys.readouterr().out
    assert "would delete" in out and str(done / "ckpt" / "prev.pt") in out
    assert (done / "ckpt" / "prev.pt").exists()

    assert tool.main(["--runs-root", str(runs), "--apply"]) == 0
    assert not (done / "ckpt" / "prev.pt").exists()
    assert (running / "ckpt" / "prev.pt").exists()
    assert tool.main(["--runs-root", str(tmp_path / "absent")]) == 0
    with pytest.raises(SystemExit):
        tool.main(["--dry-run", "--apply"])
