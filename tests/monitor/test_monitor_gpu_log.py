"""nvidia-smi sidecar (plan Task 13). The real binary is never called: a fake popen streams lines."""

import csv
import json
import signal
from pathlib import Path

import pytest

from jepa_mu.monitor import gpu_log
from jepa_mu.monitor.gpu_log import GPU_COLUMNS, parse_sample, sidecar_cmd, summarize

LINE = "2026/11/18 22:45:52.325, 49, 0, 3.33, 210, 0x0000000000000001, Not Active, Not Active, 14"


def test_parse_sample():
    row = parse_sample(LINE, ac_online=1)
    assert tuple(row) == GPU_COLUMNS
    assert row["timestamp_utc"] == "2026-11-18T22:45:52.325Z"
    assert row["sw_thermal_slowdown"] == 0 and row["hw_thermal_slowdown"] == 0
    assert row["clocks_sm_mhz"] == 210 and row["utilization_gpu"] == 0
    assert row["temperature_gpu"] == 49 and row["power_draw_w"] == 3.33
    assert row["event_reasons_active"] == "0x0000000000000001"
    assert row["memory_used_mib"] == 14 and row["ac_online"] == 1


def test_parse_sample_active_and_na():
    line = "2026/11/18 22:45:52.325, 83, 99, [N/A], 1200, 0x0000000000000060, Active, Active, 3100"
    row = parse_sample(line, ac_online=None)
    assert row["sw_thermal_slowdown"] == 1 and row["hw_thermal_slowdown"] == 1
    assert row["power_draw_w"] == "" and row["ac_online"] == ""


def test_parse_sample_not_supported_cells():
    line = (
        "2026/11/18 22:45:52.325, 49, 0, [Not Supported], 210, 0x0, Not Active, [Not Supported], 14"
    )
    row = parse_sample(line, ac_online=1)
    assert row["power_draw_w"] == "" and row["hw_thermal_slowdown"] == ""


def test_parse_sample_rejects_bad_lines():
    with pytest.raises(ValueError, match="Active"):
        parse_sample(LINE.replace("Not Active, Not Active", "Maybe, Not Active"), ac_online=1)
    with pytest.raises(ValueError, match="fields"):
        parse_sample(LINE + ", 7", ac_online=1)
    with pytest.raises(ValueError, match="fields"):
        parse_sample("2026/11/18 22:45:52.325, 49", ac_online=1)


def test_sidecar_cmd_no_c():
    cmd = sidecar_cmd()
    assert "-c" not in cmd
    assert cmd[cmd.index("-l") + 1] == "10"
    assert cmd[0] == "nvidia-smi" and "--format=csv,noheader,nounits" in cmd
    assert sidecar_cmd(5)[-2:] == ["-l", "5"]


def _rows(spec):
    """spec: (t_s, util, throttled, hw) -> summarize() input rows (csv-style strings)."""
    out = []
    for t, util, thr, hw in spec:
        h, rem = divmod(int(t), 3600)
        out.append(
            {
                "timestamp_utc": f"2026-11-18T{h:02d}:{rem // 60:02d}:{rem % 60:02d}.000Z",
                "utilization_gpu": str(util),
                "clocks_sm_mhz": "1500" if thr else "1700",
                "sw_thermal_slowdown": "1" if thr and not hw else "0",
                "hw_thermal_slowdown": "1" if hw else "0",
            }
        )
    return out


def test_summarize():
    busy = [(10 * i, 99, i < 3, False) for i in range(10)]
    idle = [(1000 + 10 * i, 0, True, False) for i in range(5)]  # excluded: util < 50
    s = summarize(_rows(busy + idle))
    assert s["throttle_pct"] == 30.0
    assert s["median_sm_clock_mhz"] == 1700 and isinstance(s["median_sm_clock_mhz"], int)
    assert s["cooldown_requested"] is False


def test_summarize_empty_has_none_values():
    s = summarize([])
    assert s["throttle_pct"] is None and s["median_sm_clock_mhz"] is None
    assert s["cooldown_requested"] is False


def test_summarize_cooldown_threshold():
    def run(span):
        spec = [(0, 99, False, False)]
        spec += [(t, 99, True, True) for t in range(10, 10 + span + 1, 10)]
        spec += [(10 + span + 10, 99, False, False)]
        return summarize(_rows(spec))

    short, long_ = run(590), run(600)
    assert short["hw_thermal_max_span_s"] == 590 and short["cooldown_requested"] is False
    assert long_["hw_thermal_max_span_s"] == 600 and long_["cooldown_requested"] is True


def test_summarize_two_short_hw_stretches_are_not_one_long_one():
    hw = [(t, 99, True, True) for t in range(0, 301, 10)]
    between = [(t, 99, False, False) for t in range(310, 910, 10)]  # 10 min busy, not hw
    hw2 = [(t, 99, True, True) for t in range(910, 1211, 10)]
    s = summarize(_rows(hw + between + hw2))
    assert s["hw_thermal_max_span_s"] == 300 and s["cooldown_requested"] is False


def test_summarize_gap_splits_a_hw_stretch():
    first = [(t, 99, True, True) for t in range(0, 400, 10)]
    second = [(t + 7200 + 400, 99, True, True) for t in range(0, 400, 10)]  # 2 h later
    s = summarize(_rows(first + second))
    assert s["hw_thermal_max_span_s"] == 390 and s["cooldown_requested"] is False
    # a gap of exactly 30 s (3 sampling intervals) does not split; 40 s does
    assert (
        summarize(_rows([(0, 99, True, True), (30, 99, True, True)]))["hw_thermal_max_span_s"] == 30
    )
    assert (
        summarize(_rows([(0, 99, True, True), (40, 99, True, True)]))["hw_thermal_max_span_s"] == 0
    )


def test_summarize_idle_hw_samples_do_not_extend_a_run():
    busy = [(t, 99, True, True) for t in range(0, 300, 10)]
    idle = [(t, 0, True, True) for t in range(300, 900, 10)]  # hw flag but util < 50
    s = summarize(_rows(busy + idle))
    assert s["hw_thermal_max_span_s"] == 290 and s["cooldown_requested"] is False
    only_idle = summarize(_rows([(t, 0, True, True) for t in range(0, 1000, 10)]))
    assert only_idle["hw_thermal_max_span_s"] == 0 and only_idle["cooldown_requested"] is False


class FakeProc:
    def __init__(self, lines):
        self.stdout = iter(lines)
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


def _fake_popen(lines, calls):
    def popen(cmd, **kw):
        calls.append((cmd, kw))
        return FakeProc(lines)

    return popen


def _lines(n):
    return [
        f"2026/11/18 22:45:{52 + i:02d}.325, 49, 80, 30.0, 1500, 0x0, Not Active, Not Active, 14\n"
        for i in range(n)
    ]


def _kinds(run_dir: Path) -> list[str]:
    path = run_dir / "events.jsonl"
    return [json.loads(ln)["kind"] for ln in path.read_text().splitlines()]


def test_sidecar_fake_process(tmp_path: Path):
    run_dir, all_log, calls = tmp_path / "run", tmp_path / "all.csv", []
    run_dir.mkdir()
    acs = iter([1, 1, 0])
    rc = gpu_log.run_sidecar(
        run_dir,
        "run-x",
        all_log,
        popen=_fake_popen(_lines(3), calls),
        read_ac=lambda: next(acs),
    )
    assert rc == 0
    cmd, kw = calls[0]
    assert "-c" not in cmd and kw["env"]["TZ"] == "UTC"
    own = list(csv.DictReader((run_dir / "gpu_log.csv").open()))
    allrows = list(csv.DictReader(all_log.open()))
    assert len(own) == len(allrows) == 3
    assert tuple(own[0]) == GPU_COLUMNS and tuple(allrows[0]) == ("run_id", *GPU_COLUMNS)
    assert {r["run_id"] for r in allrows} == {"run-x"}
    assert [r["ac_online"] for r in own] == ["1", "1", "0"]
    assert _kinds(run_dir) == ["ac_lost"]
    first = json.loads((run_dir / "events.jsonl").read_text().splitlines()[0])
    assert first["source"] == "gpu_log"


def test_sidecar_ac_restored_and_unknown_ac(tmp_path: Path):
    acs = iter([0, None, 1])  # None (no Mains supply readable) never raises an event
    gpu_log.run_sidecar(
        tmp_path,
        "r",
        tmp_path / "all.csv",
        popen=_fake_popen(_lines(3), []),
        read_ac=lambda: next(acs),
    )
    assert _kinds(tmp_path) == ["ac_restored"]


def test_sidecar_exits_when_parent_changes(tmp_path: Path):
    ppids = iter([100, 100, 1, 1, 1])  # first value = the parent at start
    holder = []

    def popen(cmd, **kw):
        holder.append(FakeProc(_lines(5)))
        return holder[0]

    gpu_log.run_sidecar(
        tmp_path,
        "r",
        tmp_path / "all.csv",
        popen=popen,
        read_ac=lambda: None,
        getppid=lambda: next(ppids),
    )
    rows = list(csv.DictReader((tmp_path / "gpu_log.csv").open()))
    assert len(rows) == 1 and holder[0].terminated


def test_sidecar_malformed_line_is_noted_not_fatal(tmp_path: Path):
    lines = ["garbage\n", *_lines(1)]
    gpu_log.run_sidecar(
        tmp_path, "r", tmp_path / "all.csv", popen=_fake_popen(lines, []), read_ac=lambda: None
    )
    assert len(list(csv.DictReader((tmp_path / "gpu_log.csv").open()))) == 1
    assert _kinds(tmp_path) == ["note"]


def test_sidecar_restores_sigterm_handler(tmp_path: Path):
    before = signal.getsignal(signal.SIGTERM)
    gpu_log.run_sidecar(
        tmp_path, "r", tmp_path / "a.csv", popen=_fake_popen(_lines(1), []), read_ac=lambda: 1
    )
    assert signal.getsignal(signal.SIGTERM) == before


def test_read_ac_online(tmp_path: Path):
    def supply(name, typ, online=None):
        d = tmp_path / name
        d.mkdir()
        (d / "type").write_text(typ + "\n")
        if online is not None:
            (d / "online").write_text(online + "\n")

    assert gpu_log.read_ac_online(tmp_path) is None  # no Mains supply at all
    supply("BAT0", "Battery")
    supply("AC", "Mains", "0")
    assert gpu_log.read_ac_online(tmp_path) == 0
    supply("ADP1", "Mains", "1")
    assert gpu_log.read_ac_online(tmp_path) == 1
