"""The throughput reference and the queue's 75% run-mean verdict (plan Task 19).

Spec: 05:1155-1159 (the 75% stop), 06:559-561 (the 60% alert, tested in
``tests/train/test_train_throughput.py``); digest C G-13, §6 item 12; controller ruling X8; plan
R12.

``results/throughput_ref.csv`` is Task 18's layout (``analysis.g3_cost.REF_COLUMNS``), written by
Task 28's ``write_g3``. The run path (queue, run, budget, throughput) imports only
``analysis.results_io``; ``runner.grid`` also reads the G3 record and frozen readings. So
``runner.throughput`` restates the layout, and these tests (which may import anything) pin the
two equal and read a table that ``analysis.g3_cost.ref_table`` itself produced. Every other table
is a fixture CSV in ``tmp_path``.
The grid configs come from ``fixtures.grid_root``, typed through the real resolver.
"""

import dataclasses
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
from fixtures.cells import write_cells
from fixtures.grid_root import grid_config, make_root
from fixtures.p1_runs import LOG_COLUMNS, log_row, make_run_dir, write_log, write_summary

from jepa_mu.analysis import g3_cost
from jepa_mu.runner import throughput as tp
from jepa_mu.runner.plan import GRID_CELLS_PRE_G3
from jepa_mu.runner.resolve import REPO_ROOT, ConfigError, read_run_config
from jepa_mu.utils.log import CsvLog, encode_csv_line

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "configs" / "runs"
S_PILOT = REPO / "tests" / "fixtures" / "p1b_golden" / "runs" / "p1-forda-b1-sup-s0.yaml"
# A fixture table in Task 18's layout: (slot, backbone, arm, micro_batch, img_per_s, n_epochs,
# source). forda b1 jepa has its 256 row and an -mb128 fallback's row; sc35 has no variant rows.
ROWS = (
    ("cifar100", "b1", "jepa", "256", "1500.0", "150", "timing"),
    ("forda", "b1", "jepa", "128", "800.0", "25", "timing"),
    ("forda", "b1", "jepa", "256", "1000.0", "25", "timing"),
    ("forda", "b1", "sup", "256", "1200.0", "1", "shape"),
    ("sc35", "b2", "sup", "256", "2000.0", "1", "shape"),
)


def write_table(path: Path, rows=ROWS, columns=tp.REF_COLUMNS) -> Path:
    path.write_bytes(b"".join(encode_csv_line(list(r)) for r in (columns, *rows)))
    return path


@pytest.fixture
def root(tmp_path):
    """A scratch ``--root`` whose cells.csv swaps sc35__b2 for sc35b__b2 (an SC variant cell)."""
    r = make_root(tmp_path / "root")
    cells = [c if c != "sc35__b2" else "sc35b__b2" for c in GRID_CELLS_PRE_G3]
    write_cells(r / "results" / "cells.csv", cells)
    return r


def grid(root: Path, run_id: str):
    path = grid_config(root, run_id)
    return read_run_config(path, root=root / "configs", cells_csv=root / "results" / "cells.csv")


def write_train_log(run_dir: Path, rows: list[dict]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    log = CsvLog(run_dir / "train_log.csv", LOG_COLUMNS)  # the loop's 17 columns, as it writes
    for r in rows:
        log.append(r)
    return run_dir


# --------------------------------------------------------------------------- the data contract


def test_ref_columns_pinned_to_g3_cost():
    """REF_COLUMNS and SC_VARIANTS restate analysis.g3_cost's (the run path imports only
    analysis.results_io); the table sits where R12 puts it."""
    assert tp.REF_COLUMNS == g3_cost.REF_COLUMNS
    assert dict(tp.SC_VARIANTS) == dict(g3_cost.SC_VARIANTS)
    assert tp.THROUGHPUT_REF_CSV == REPO_ROOT / "results/throughput_ref.csv"
    assert tp.THROUGHPUT_REF_CSV == REPO_ROOT / tp.THROUGHPUT_REF_REL


def test_ref_for_reads_a_g3_cost_table(tmp_path, root):
    """End to end over the contract: P1 runs -> analysis.g3_cost.ref_table -> the CSV as
    write_g3 writes it (REF_COLUMNS header, one line per row) -> ref_for, value exact."""
    runs = tmp_path / "runs"
    d = make_run_dir(runs, "p1-forda-b1-jepa-s0")
    write_summary(d, stopped_by="epoch_cap", epochs=30, steps=30 * 12, spe=12)
    imgs = [500.0 if e <= 5 else 1000.0 + (e % 3) * 7.25 for e in range(1, 31)]
    write_log(d, [log_row(e, 12 * e, 10.0, img_per_s=imgs[e - 1]) for e in range(1, 31)])
    d = make_run_dir(runs, "p1-sc35-b2-sup-s0-shape")
    write_summary(d, stopped_by="max_steps", epochs=1, steps=200, spe=331)
    write_log(d, [log_row(1, 200, 61.0, t_train_s=60.0, img_per_s=2048.5)])
    rows = g3_cost.ref_table(runs)
    table = write_table(
        tmp_path / "throughput_ref.csv", [[r[c] for c in tp.REF_COLUMNS] for r in rows]
    )
    want = statistics.median(imgs[5:])  # R13: epochs >= 6
    for run_id in ("p2-forda-b1-jepa-s1", "p2-forda-b1-jepa-s0-lrB"):
        assert tp.ref_for(grid(root, run_id), device_type="cuda", table=table) == want
    assert tp.ref_for(grid(root, "p4-sc35b-b2-sup-s0"), device_type="cuda", table=table) == 2048.5


# --------------------------------------------------------------------------- ref_for


def test_ref_for_none_on_p1_and_cpu(tmp_path, root):
    """C G-13: no guard runs on P1 or on CPU runs, and Arm R trains nothing. Each P1 kind has a
    matching row here, so None is the rule's; none of them needs the table at all."""
    table, absent = write_table(tmp_path / "throughput_ref.csv"), tmp_path / "absent.csv"
    ids = ("p1-forda-b1-jepa-s0", "p1-forda-b1-sup-s0-shape", "p1-cifar100-b1-jepa-s0-mulo")
    p1 = [read_run_config(RUNS / f"{rid}.yaml") for rid in ids] + [read_run_config(S_PILOT)]
    assert [c.run.kind for c in p1] == ["timing", "shape", "smoke", "s_pilot"]
    final, rand = grid(root, "p2-forda-b1-jepa-s1"), grid(root, "p2-forda-b1-rand-s0")
    assert tp.ref_for(final, device_type="cuda", table=table) == 1000.0  # the control
    for t in (table, absent):
        for cfg in p1:
            assert tp.ref_for(cfg, device_type="cuda", table=t) is None, cfg.run.run_id
        assert tp.ref_for(final, device_type="cpu", table=t) is None  # the CPU rehearsal
        assert tp.ref_for(rand, device_type="cuda", table=t) is None


def test_ref_for_missing_table_on_cuda_refuses(tmp_path, root):
    """R-T19b (over the brief's "None ... or no table"): grid configs exist only once G3 has
    written the table, so a trained grid kind on CUDA with no table is a missing G3 artifact. It
    is refused (ConfigError: runner.run's exit 2, a refusal that halts once), never a run with
    neither the 60% alert nor the 75% stop."""
    for run_id in ("p2-forda-b1-jepa-s1", "p2-forda-b1-sup-s0-lrA", "p6-cifar100-b1-jepa-s0"):
        with pytest.raises(ConfigError, match="throughput_ref.csv missing: G3 writes it"):
            tp.ref_for(grid(root, run_id), device_type="cuda", table=tmp_path / "absent.csv")


def test_ref_for_reads_its_row(tmp_path, root):
    """The row of (slot, backbone, arm, micro_batch): every trained grid kind, both arms, and the
    micro-batch fixed at G3 (an -mb fallback has its own row)."""
    table = write_table(tmp_path / "throughput_ref.csv")
    want = {
        "p2-forda-b1-jepa-s1": 1000.0,  # P final
        "p2-forda-b1-jepa-s0-lrA": 1000.0,  # P sweep
        "p2-forda-b1-sup-s2": 1200.0,  # S final
        "p2-forda-b1-sup-s0-lrC": 1200.0,  # S sweep
        "p6-cifar100-b1-jepa-s0": 1500.0,  # anchor
    }
    got = {rid: tp.ref_for(grid(root, rid), device_type="cuda", table=table) for rid in want}
    assert got == want
    cfg = grid(root, "p2-forda-b1-jepa-s1")
    mb128 = dataclasses.replace(cfg, trainer=dataclasses.replace(cfg.trainer, micro_batch=128))
    assert tp.ref_for(mb128, device_type="cuda", table=table) == 800.0


def test_ref_for_sc_variants_read_sc35(tmp_path, root):
    """RD-D2 / C G-13: an SC variant (sc35b, sc35c) reads sc35's row; this table has no
    variant row at all."""
    table = write_table(tmp_path / "throughput_ref.csv")
    cfg = grid(root, "p4-sc35b-b2-sup-s0")
    assert cfg.run.dataset == "sc35b"
    assert tp.ref_for(cfg, device_type="cuda", table=table) == 2000.0
    sc35c = dataclasses.replace(cfg, run=dataclasses.replace(cfg.run, dataset="sc35c"))
    assert tp.ref_for(sc35c, device_type="cuda", table=table) == 2000.0


def test_ref_for_refuses_a_bad_table(tmp_path, root):
    """R-T19a: a table that exists must answer exactly. A grid run without its row, a key twice,
    another layout, a ragged or undecodable line or a non-positive rate is a refusal
    (ConfigError, runner.run's exit 2), never a crash that retries every grid row in turn and
    never a silently unguarded run. The message names the table."""
    cfg = grid(root, "p2-forda-b1-jepa-s1")
    path = tmp_path / "t.csv"
    b2 = grid(root, "p2-forda-b2-jepa-s1")

    def refused(match, run=cfg, table=path):
        with pytest.raises(ConfigError, match=match) as info:
            tp.ref_for(run, device_type="cuda", table=table)
        assert str(table) in str(info.value)

    write_table(path)
    refused("no row", run=b2)
    write_table(path, (*ROWS, ROWS[2]))
    refused("2 rows")
    write_table(path, [r[:-1] for r in ROWS], tp.REF_COLUMNS[:-1])
    refused("header")
    write_table(path, [*ROWS[:2], ROWS[2][:-1], *ROWS[3:]])
    refused("cells")
    path.write_bytes(encode_csv_line(list(tp.REF_COLUMNS)) + b"forda,b1,jepa,256,\xff,1,x\n")
    refused("UTF-8")
    for bad in ("0.0", "-5.0", "", "nan", "inf", "fast"):
        write_table(path, [*ROWS[:2], (*ROWS[2][:4], bad, *ROWS[2][5:]), *ROWS[3:]])
        refused("img_per_s")


# --------------------------------------------------------------------------- the 75% verdict


def test_run_mean_halt(tmp_path):
    """C §6 item 12: 2 epochs x 12 x 256 / (4.0 + 5.0) = 682.67 img/s -> ratio 0.6827 < 0.75
    -> halt."""
    d = write_train_log(tmp_path / "run", [
        log_row(1, 12, 10.0, t_train_s=4.0, img_per_s=768.0),
        log_row(2, 24, 10.0, t_train_s=5.0, img_per_s=614.4),
    ])  # fmt: skip
    mean = tp.run_mean_img_per_s(d, 12)
    assert mean == 2 * 12 * 256 / (4.0 + 5.0)
    assert mean == pytest.approx(682.67, abs=0.005)
    ratio, halt = tp.throughput_verdict(d, 1000.0, 12)
    assert ratio == pytest.approx(0.6827, abs=5e-5) and halt is True
    assert tp.HALT_FRACTION == 0.75


def test_verdict_halts_only_below_075(tmp_path):
    """05:1157: "< 75%" is strict. 1 epoch x 3 x 256 / 1.0 = 768 img/s: exactly 0.75 of 1024
    goes on, a hair below halts, and the default batch is the pinned 256."""
    d = write_train_log(tmp_path / "run", [log_row(1, 3, 2.0, t_train_s=1.0)])
    assert tp.run_mean_img_per_s(d, 3) == 768.0 == tp.run_mean_img_per_s(d, 3, batch=256)
    assert tp.throughput_verdict(d, 1024.0, 3) == (0.75, False)
    ratio, halt = tp.throughput_verdict(d, 1024.0 * (1 + 1e-12), 3)
    assert ratio < 0.75 and halt is True
    assert tp.throughput_verdict(d, 500.0, 3) == (768.0 / 500.0, False)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="ref"):
            tp.throughput_verdict(d, bad, 3)


def test_run_mean_counts_each_epoch_once(tmp_path):
    """The mean must not double-count: the loop's log holds epochs 1..n once each (a resume
    rewinds it before appending), so a repeated or missing epoch, a step that is not epoch x
    spe (also how a wrong spe shows), a cell that is not a number or an unusable t_train_s is
    refused (ConfigError, naming the log), never averaged."""
    good = [log_row(e, 12 * e, 10.0, t_train_s=4.0) for e in (1, 2, 3)]
    cases = {
        "repeat": [good[0], good[1], good[1], good[2]],
        "gap": [good[0], good[2]],
        "order": [good[1], good[0], good[2]],
        "step": [*good[:2], log_row(3, 35, 10.0, t_train_s=4.0)],
        "epoch_cell": [*good[:2], log_row("x", 36, 10.0, t_train_s=4.0)],
        "step_cell": [*good[:2], log_row(3, None, 10.0, t_train_s=4.0)],
        "zero": [*good[:2], log_row(3, 36, 10.0, t_train_s=0.0)],
        "empty": [*good[:2], log_row(3, 36, 10.0, t_train_s=None)],
    }
    for name, rows in cases.items():
        d = write_train_log(tmp_path / name, rows)
        with pytest.raises(ConfigError, match=r"train_log\.csv"):
            tp.run_mean_img_per_s(d, 12)
        with pytest.raises(ConfigError, match=r"train_log\.csv"):
            tp.throughput_verdict(d, 1000.0, 12)
    d = write_train_log(tmp_path / "good", good)
    assert tp.run_mean_img_per_s(d, 12) == 3 * 12 * 256 / 12.0
    with pytest.raises(ConfigError, match="spe 11"):
        tp.run_mean_img_per_s(d, 11)  # the right log, the wrong spe


def test_run_mean_without_an_epoch(tmp_path):
    """A run that diverged inside epoch 1 exits 0 with no row: it measured nothing, so its mean
    is NaN and it never halts the queue. Only a divergence explains an empty log, so the run's
    train_summary.json must say ``stopped_by: diverged`` (any other stop, or no readable summary,
    is a ConfigError), and a run with no train_log.csv at all is refused too."""
    d = write_train_log(tmp_path / "diverged", [])
    write_summary(d, stopped_by="diverged", epochs=0, steps=0, spe=12)
    assert math.isnan(tp.run_mean_img_per_s(d, 12))
    ratio, halt = tp.throughput_verdict(d, 1000.0, 12)
    assert math.isnan(ratio) and halt is False
    d = write_train_log(tmp_path / "capped", [])
    write_summary(d, stopped_by="epoch_cap", epochs=0, steps=0, spe=12)
    with pytest.raises(ConfigError, match="'epoch_cap'"):
        tp.throughput_verdict(d, 1000.0, 12)
    d = write_train_log(tmp_path / "no_summary", [])
    with pytest.raises(ConfigError, match=r"train_summary\.json"):
        tp.throughput_verdict(d, 1000.0, 12)
    (d / "train_summary.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"train_summary\.json"):
        tp.throughput_verdict(d, 1000.0, 12)
    with pytest.raises(ConfigError, match=r"train_log\.csv"):
        tp.throughput_verdict(tmp_path / "missing", 1000.0, 12)


# --------------------------------------------------------------------------- imports


def test_imports_neither_analysis_nor_torch():
    """The queue imports this module: no torch, no numpy, and never analysis (the table is a
    data contract, not an import)."""
    code = (
        "import sys, jepa_mu.runner.throughput\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy')"
        " or m.startswith('jepa_mu.analysis'))\n"
        "print(bad)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"
