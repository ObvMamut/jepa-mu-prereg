"""Synthetic P1 run directories, shared by the analysis tests (plan Task 7; first built for 15a).

Every run directory here is synthetic: a committed P1 config copied in as ``config.yaml`` (the
run.py copy), a ``train_summary.json``, a ``train_log.csv`` written through ``utils.log.CsvLog``
with the loop's 17 columns, and a ``mediators.jsonl`` written through ``utils.log.JsonlLog`` as
``asdict(Snapshot) | {"encoder": "online"}``. Those are the formats the loop and the runner write,
so tests built on these pin what ``analysis.p1`` and its G3 consumers read without importing the
loop or the runner.

The builders are general on purpose (a run id, a root, the numbers that vary); Task 18 builds its
projection fixtures from them. Import as ``from fixtures.p1_runs import ...`` (``tests/`` is on
``sys.path``: it holds ``conftest.py`` and no ``__init__.py``).
"""

import math
import shutil
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from jepa_mu.mediators.snapshots import Snapshot, snapshot_steps
from jepa_mu.runner.budget import charge
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.log import CsvLog, JsonlLog, atomic_write_json, event

REPO = Path(__file__).resolve().parents[2]
RUN_CONFIGS = REPO / "configs" / "runs"
MULO, MUHI = "p1-cifar100-b1-jepa-s0-mulo", "p1-cifar100-b1-jepa-s0-muhi"
TIMING_RUN = "p1-sc35-b1-jepa-s0"  # a committed 30-epoch timing config, for long-run fixtures
SMOKE_SPE = 175  # cifar100: 45,000 train rows // 256

# The loop's train_log.csv columns (Task 9 brief / Task 15a addendum), in order.
LOG_COLUMNS = (
    "epoch", "step", "lr", "train_loss", "val_metric", "improved", "best_epoch", "gpu_s_epoch",
    "gpu_s_cum", "epoch_wall_s", "img_per_s", "t_train_s", "t_val_s", "t_snap_s", "t_ckpt_s",
    "t_other_s", "ts_utc",
)  # fmt: skip


# --------------------------------------------------------------------------- run directories


def make_run_dir(root: Path, run_id: str) -> Path:
    d = root / run_id
    d.mkdir(parents=True)
    shutil.copyfile(RUN_CONFIGS / f"{run_id}.yaml", d / "config.yaml")
    return d


def log_row(epoch: int, step: int, wall: float, **over) -> dict:
    row = {c: 0.0 for c in LOG_COLUMNS}
    row.update(
        epoch=epoch, step=step, lr=1e-3, train_loss=1.0, val_metric=1.0, improved=False,
        best_epoch=1, epoch_wall_s=wall, ts_utc="2026-11-19T00:00:00Z",
    )  # fmt: skip
    row.update(over)
    return row


def write_log(run_dir: Path, rows: list[dict]) -> None:
    log = CsvLog(run_dir / "train_log.csv", LOG_COLUMNS)
    for r in rows:
        log.append(r)


def write_summary(run_dir: Path, *, stopped_by: str, epochs: int, steps: int, spe: int,
                  peak: int | None = None) -> None:  # fmt: skip
    atomic_write_json(
        run_dir / "train_summary.json",
        {
            "stopped_by": stopped_by,
            "epochs_trained": epochs,
            "steps": steps,
            "best_epoch": epochs,
            "gpu_s": 1.0,
            "peak_vram_bytes": peak,
            "resumed": False,
            "spe": spe,
        },
    )


def write_stop(run_dir: Path, *, stopped_by: str, epoch: int, step: int, ckpt_s: float,
               final_snapshot_s: float) -> None:  # fmt: skip
    """The loop's stop order (Task 9 ruling): row, stop-time checkpoint, final snapshot, stop."""
    event(run_dir, "checkpoint", "trainer", epoch=epoch, step=step, duration_s=ckpt_s)
    event(run_dir, "stop", "trainer", stopped_by=stopped_by, epoch=epoch, step=step,
          ckpt_s=ckpt_s, final_snapshot_s=final_snapshot_s)  # fmt: skip


def snap(step: int, spe: int, sv_c, rankme_c: float, roles: tuple[str, ...] = ()) -> Snapshot:
    sv_c = tuple(float(v) for v in sv_c)
    return Snapshot(
        step=step,
        epoch_frac=step / spe,
        roles=roles or (("init",) if step == 0 else ("quarter",)),
        sv=sv_c,
        sv_c=sv_c,
        rankme=rankme_c,
        rankme_c=rankme_c,
        n_rows=2048,
        probe_set_hash="medprobe-sha",
    )


def write_mediators(run_dir: Path, snaps) -> None:
    log = JsonlLog(run_dir / "mediators.jsonl")
    for s in snaps:
        log.append(asdict(s) | {"encoder": "online"})


S0 = np.arange(16, 0, -1, dtype=np.float64)  # step-0 centred spectrum, descending


def spectrum_with_count(c: int) -> np.ndarray:
    """Descending spectrum with exactly ``c`` modes above S0 (kappa = 1, strict)."""
    return np.concatenate([2.0 * S0[:c], 0.5 * S0[c:]])


def smoke_dir(root: Path, run_id: str, *, slope: float, count: int, epochs: int = 75,
              nan_val_epoch: int | None = None, class_agrees: bool | None = True,
              stopped_by: str = "epoch_cap") -> Path:  # fmt: skip
    """A smoke run: centred RankMe = 10 + slope * step/spe on the early window, and the realized
    count at the end of epoch 5 equal to ``count``."""
    d = make_run_dir(root, run_id)
    spe = SMOKE_SPE
    write_summary(d, stopped_by=stopped_by, epochs=epochs, steps=epochs * spe, spe=spe)
    rows = []
    for e in range(1, epochs + 1):
        val = math.nan if e == nan_val_epoch else 1.0 / e
        rows.append(log_row(e, e * spe, 60.0, val_metric=val))
    write_log(d, rows)
    snaps = []
    for step in snapshot_steps(spe, epochs * spe):
        sv = spectrum_with_count(count) if step == 5 * spe else S0
        snaps.append(snap(step, spe, sv, 10.0 + slope * (step / spe)))
    write_mediators(d, snaps)
    atomic_write_json(d / "step0_mu.json", {"run_id": run_id, "class_agrees": class_agrees})
    return d


def drop_snapshot(run_dir: Path, step: int) -> None:
    path = run_dir / "mediators.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    kept = [ln for ln in lines if f'"step":{step},' not in ln]
    assert len(kept) == len(lines) - 1
    path.write_text("".join(kept))


def timing_dir(root: Path, run_id: str, spe: int, wall: float = 10.0) -> Path:
    d = make_run_dir(root, run_id)
    write_summary(d, stopped_by="epoch_cap", epochs=30, steps=30 * spe, spe=spe)
    write_log(d, [log_row(e, e * spe, wall + (2.0 if e <= 5 else 0.0)) for e in range(1, 31)])
    return d


def shape_dir(root: Path, run_id: str, spe: int, t_train: float) -> Path:
    d = make_run_dir(root, run_id)
    write_summary(d, stopped_by="epoch_cap", epochs=1, steps=spe, spe=spe)
    write_log(d, [log_row(1, spe, t_train + 1.0, t_train_s=t_train, t_val_s=1.0)])
    write_stop(d, stopped_by="epoch_cap", epoch=1, step=spe, ckpt_s=0.5, final_snapshot_s=0.0)
    return d


# --------------------------------------------------------------------------- attempts and pilots

_T0 = datetime(2026, 11, 19, tzinfo=UTC)


def _utc(t: datetime) -> str:
    """``utils.log.utc_now``'s format: milliseconds and ``Z``."""
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def write_event_at(run_dir: Path, kind: str, ts: datetime, **fields) -> None:
    """One ``events.jsonl`` line with a chosen ``ts_utc`` (``utils.log.event`` stamps the
    present, which a fixture of past attempts cannot use)."""
    rec = {"ts_utc": _utc(ts), "kind": kind, "source": "queue", **fields}
    with (run_dir / "events.jsonl").open("ab") as f:
        f.write(canonical_json(rec).encode("utf-8"))  # ends in a newline


def attempts_dir(root: Path, run_id: str, attempts: list[list[float]], spe: int = 10) -> Path:
    """A run whose log spans several attempts: one ``attempt_start`` event per attempt, and one
    log row per epoch (epochs continue across attempts) stamped at its attempt's start plus the
    attempt's cumulative ``epoch_wall_s``. Attempts start a day apart."""
    d = make_run_dir(root, run_id)
    rows, epoch = [], 0
    for k, walls in enumerate(attempts):
        start = _T0 + timedelta(days=k)
        write_event_at(d, "attempt_start", start, attempt=k + 1)
        cum = 0.0
        for w in walls:
            epoch += 1
            cum += w
            rows.append(log_row(epoch, epoch * spe, w, ts_utc=_utc(start + timedelta(seconds=cum))))
    write_log(d, rows)
    write_summary(d, stopped_by="epoch_cap", epochs=epoch, steps=epoch * spe, spe=spe)
    return d


def s_pilot_dir(root: Path, run_id: str, *, stopped_by: str, walls: list[float],
                gpus: list[float], best_epoch: int | None) -> Path:  # fmt: skip
    """An Arm S plateau pilot. It needs no ``config.yaml`` (no S config is committed: they are
    generated by ``runner.p1.write_p1b``); the run id carries everything the reader uses."""
    d = root / run_id
    d.mkdir(parents=True)
    write_log(
        d,
        [
            log_row(e, e, w, gpu_s_epoch=g)
            for e, (w, g) in enumerate(zip(walls, gpus, strict=True), 1)
        ],
    )
    atomic_write_json(
        d / "train_summary.json",
        {
            "stopped_by": stopped_by,
            "epochs_trained": len(walls),
            "steps": len(walls),
            "best_epoch": best_epoch,
            "gpu_s": float(sum(gpus)),
            "peak_vram_bytes": None,
            "resumed": False,
            "spe": 1,
        },
    )
    return d


def set_state(runs_root: Path, run_id: str, state: str) -> Path:
    """A minimal ``status.json`` (``runner.run.read_status`` reads only ``state``)."""
    d = runs_root / run_id
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d / "status.json", {"run_id": run_id, "state": state})
    return d


def write_queue_file(path: Path, rows: list[tuple[str, str]]) -> Path:
    """A queue CSV of ``(run_id, budget_category)`` train rows, in order, ``max_resumes`` 1."""
    lines = ["order,run_id,kind,depends_on,max_resumes,budget_category"]
    lines += [f"{i},{rid},train,,1,{cat}" for i, (rid, cat) in enumerate(rows, 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- ledgered runs
# The G3 cost model's builders (Task 18), shared with Task 28's tests: runs with every column
# ``analysis.p1.p1_rates`` reads, and one ledger attempt per run (R-T18c).


def charge_attempt(
    path: Path,
    run_id: str,
    attempt: int,
    wall_s: float,
    outcome: str = "done",
    category: str = "row1/timing",
) -> None:
    charge(
        path,
        run_id=run_id,
        attempt=attempt,
        category=category,
        wall_s=wall_s,
        cuda_gpu_s=0.0,
        start_utc="2026-11-19T00:00:00.000Z",
        end_utc="2026-11-19T01:00:00.000Z",
        outcome=outcome,
        code_commit="0" * 40,
    )


def timing_run(
    root: Path,
    run_id: str,
    spe: int,
    *,
    wall: float,
    gpu: float,
    t_train: float = 0.0,
    t_val: float = 0.0,
    img: float = 1000.0,
    epochs: int = 30,
) -> Path:
    """A finished timing run: epochs 1-5 slower (R13 ignores them), epochs 6..N at ``wall``. As
    in the loop, ``t_other_s`` is the rest of the epoch, so the components sum to the wall
    (``timing_dir`` with its GPU, time-component and img/s columns set)."""
    d = make_run_dir(root, run_id)
    write_summary(d, stopped_by="epoch_cap", epochs=epochs, steps=epochs * spe, spe=spe)
    rows = []
    for e in range(1, epochs + 1):
        slow = 5.0 if e <= 5 else 0.0
        rows.append(
            log_row(
                e,
                e * spe,
                wall + slow,
                gpu_s_epoch=gpu,
                t_train_s=t_train,
                t_val_s=t_val + slow,
                t_other_s=wall - t_train - t_val,
                img_per_s=img / 2 if slow else img + (e % 2) * 100.0,
            )
        )
    write_log(d, rows)
    return d


def shape_run(
    root: Path,
    run_id: str,
    *,
    spe: int,
    steps: int,
    t_train: float,
    gpu: float,
    t_val: float = 1.0,
    ckpt: float = 0.5,
    snap: float = 0.0,
    img: float = 900.0,
    stopped_by: str | None = None,
) -> Path:
    """A finished shape run of ``steps`` steps (``min(200, spe)``); its epoch projects to
    ``t_train/steps * spe + t_val + snap + ckpt`` (``analysis.p1.shape_rate``)."""
    d = make_run_dir(root, run_id)
    stop = stopped_by or ("epoch_cap" if steps == spe else "max_steps")
    write_summary(d, stopped_by=stop, epochs=1, steps=steps, spe=spe)
    write_log(
        d,
        [
            log_row(
                1,
                steps,
                t_train + t_val,
                t_train_s=t_train,
                t_val_s=t_val,
                gpu_s_epoch=gpu,
                img_per_s=img,
            )
        ],
    )
    write_stop(d, stopped_by=stop, epoch=1, step=steps, ckpt_s=ckpt, final_snapshot_s=snap)
    return d


def launch_ledger(root: Path, launch: float) -> Path:
    """Give every run under ``root`` one fresh, completed queue attempt whose ledger ``wall_s``
    is its logged epochs plus ``launch`` (R-T18c); idempotent, so a test can call it twice."""
    ledger = root / "budget.csv"
    for d in sorted(p for p in root.iterdir() if (p / "config.yaml").is_file()):
        events = d / "events.jsonl"
        if events.is_file() and b"attempt_start" in events.read_bytes():
            continue
        write_event_at(d, "attempt_start", _T0, attempt=1)
        logged = (d / "train_log.csv").read_text().splitlines()
        col = logged[0].split(",").index("epoch_wall_s")
        charge_attempt(
            ledger, d.name, 1, sum(float(r.split(",")[col]) for r in logged[1:]) + launch
        )
    return ledger
