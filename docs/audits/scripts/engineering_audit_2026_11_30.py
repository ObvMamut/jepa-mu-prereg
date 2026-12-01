#!/usr/bin/env python3
"""Engineering audit of every completed training run, P1-P3 and the done P4 rows (2026-11-30).

Report: ``docs/audits/2026-11-30-engineering-audit-p1-p4.md`` (beside this directory's parent).

How to run (from the main checkout, the GPU hidden, niced, one process):

    cd /home/mamut/all/programming/JEPA-RESEARCH && CUDA_VISIBLE_DEVICES= nice -n 10 \
        uv run --frozen --offline --no-sync python -I -B <this file> [--json OUT] [--tmp DIR]

Read-only on the repository. Every repository file is opened for reading only; the ledgers'
lock files are never taken (the live P4 queue owns them). The one import from the package is
``jepa_mu.runner.budget`` (``category_for``, ``CATEGORIES``, ``spent_h``), and ``spent_h`` is
run on filtered copies of ``results/budget.csv`` written to a temporary directory outside the
repository (``--tmp``, default the system temporary directory), so its shared lock lands
there. Output: the results as JSON on stdout, and with ``--json`` the same at a path outside
the repository. ``--mutation-test`` instead perturbs each clause of the plateau rule in turn
and reports how many runs the replay then fails (it must fail some: the check is not vacuous).

Integrity boundary (the study is pre-registered and mid-grid; outcome peeking is forbidden):

* ``results/results.csv`` is read through ``read_csv_columns`` with exactly the columns in
  ``RESULTS_ALLOWED``; every other column (``value``, ``metric``, ``rank_slope_e1``,
  ``rankme_*``, ``realized_unstable_count``, ``probe_lr``, ...) is dropped as the row is parsed
  and never stored, printed or computed on.
* ``train_log.csv`` is read with ``TRAIN_LOG_ALLOWED`` only: ``epoch`` and ``val_metric`` (the
  plateau rule's input), ``best_epoch`` (its recorded output), ``step`` (for steps per epoch,
  which sets W_ep) and ``gpu_s_cum`` (Arm S's compute-cap rule). ``val_metric`` values are
  compared, never printed.
* Never opened: ``results/interim/``, ``results/derived.csv``, any benefit or predictor CSV,
  ``train_summary.json``, ``rows.csv``, ``eval/``, ``features/``, ``mediators.jsonl``.

Deterministic: the P4 scope is pinned (``P4_SCOPE``, the two P4 rows whose status was done at
the audit), every iteration is sorted, and the live, growing files (``budget.csv``,
``gpu_log_all.csv``, the P4 console) are filtered to the pinned scope or to fixed windows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import yaml

from jepa_mu.runner import budget

DEFAULT_REPO = Path("/home/mamut/all/programming/JEPA-RESEARCH")
PHASES = ("p1", "p2", "p3", "p4")
QUEUES = {"p1": ("p1a", "p1b"), "p2": ("p2a",), "p3": ("p3a",), "p4": ("p4a",)}
# The P4 rows whose status.json state was terminal (done) when the audit ran, 2026-11-30.
P4_SCOPE = ("p4-sc35-b1-jepa-s0-lrA", "p4-sc35-b1-jepa-s0-lrB")
CONSOLES = {q: f"runs/{q}-console.log" for qs in QUEUES.values() for q in qs}
SMOKE_CONSOLES = {
    "p1": ("runs/smoke-p1-console.log", "runs/smoke-p1-b3429ec-console.log"),
    "p2": ("runs/smoke-p2-console.log", "runs/smoke-p2-console-2.log"),
    "p3": ("runs/p3-smoke-console.log",),
    "p4": ("runs/p4-smoke-console.log",),
}

RESULTS_ALLOWED = (
    "run_id", "phase", "arm", "train_seed", "epochs_trained", "stopped_by", "train_gpu_h",
    "peak_vram_gib", "throttle_pct", "median_sm_clock_mhz", "config_hash", "code_commit",
    "env_fingerprint", "status",
)  # fmt: skip
TRAIN_LOG_ALLOWED = ("epoch", "step", "val_metric", "best_epoch", "gpu_s_cum")

# The G3 epoch caps (gate ledger Entry 10's micro-batch/cap table; prereg 10.7 "Epoch caps").
G3_CAP = {"forda": 300, "elecdev": 300, "pendigits": 300, "audiomnist": 100, "sc35": 80}
REL = 1e-3  # prereg 10.7 / 02 1.6 (A15)

ATTENTION_MSGS = {
    "flash": "Flash Attention defaults to a non-deterministic algorithm.",
    "mem_efficient": "Memory Efficient attention defaults to a non-deterministic algorithm.",
    "cudnn": "cuDNN Attention defaults to a non-deterministic algorithm.",
}
GENERIC_MSG = "does not have a deterministic implementation"
GC_FORBIDDEN = ("last.pt", "best.pt", "prev.pt")  # 9.6: deleted from ckpt/ at gc
GC_KEPT = ("init.pt", "primary.pt", "hfix.pt")

# --------------------------------------------------------------------------- ledger figures
# Quoted from results/gate-ledger.md (hours, 3 decimals as printed there).
LEDGER_P1_BY_CATEGORY = {  # Entry 8, "Budget" table
    "row3/rebench": 1.002, "row2/smoke-pair": 1.923, "row1/timing": 2.000,
    "row1/shape": 0.271, "row1/eval": 0.036, "row1/s-pilot": 1.887,
    "reserve/phase-smoke": 0.848,
}  # fmt: skip
LEDGER_P1_TOTAL = 7.968
LEDGER_P2_SPENT = 13.903  # Entry 15, checklist item 4 ("spent 13.903 h")
LEDGER_P2_WEEKLY = {  # Entry 15, weekly block "Budget (runner.budget.spent_h per category)"
    "reserve/phase-smoke": 1.052, "reserve/tuning": 1.126, "row1/eval": 0.036,
    "row1/s-pilot": 1.887, "row1/shape": 0.271, "row1/timing": 2.000, "row13/eval": 0.050,
    "row2/smoke-pair": 1.923, "row3/rebench": 1.002, "row4/ts-p": 3.485, "row5/ts-s": 1.078,
}  # fmt: skip
LEDGER_P2_WEEKLY_TOTAL = 13.911
LEDGER_P3_SPENT = 19.140  # Entry 16, checklist item 4 and weekly block
LEDGER_P3_WEEKLY = {
    "reserve/phase-smoke": 1.106, "reserve/tuning": 2.083, "row1/eval": 0.036,
    "row1/s-pilot": 1.887, "row1/shape": 0.271, "row1/timing": 2.000, "row13/eval": 0.093,
    "row2/smoke-pair": 1.923, "row3/rebench": 1.002, "row4/ts-p": 3.485, "row5/ts-s": 1.078,
    "row6/au-p": 3.016, "row7/au-s": 1.159,
}  # fmt: skip
LEDGER_THROUGHPUT = {  # Entry 15 / 16 checklist item 5
    "p2": {"checks": 108, "min": 0.979, "max": 1.810, "median": 1.231},
    "p3": {"checks": 36, "min": 0.903, "max": 1.040, "median": 0.996},
}
LEDGER_WEEKLY_THERMAL = {  # Entry 15 / 16 weekly blocks (window end, busy, throttled min, derate)
    "entry15": {"end": "2026-11-21T14:51", "busy": 4445, "throttled_min": 692.6667,
                "derate": 0.9574},
    "entry16": {"end": "2026-11-21T21:54", "busy": 6249, "throttled_min": 946.5000,
                "derate": 0.9697},
}  # fmt: skip
# The ledger prints its window to the minute. Each block is tried with its printed end minute
# excluded and included (the render ran within that minute or just after it).
WEEKLY_WINDOW_ENDS = {
    "entry15": ("2026-11-21T14:51", "2026-11-21T14:52"),
    "entry16": ("2026-11-21T21:54", "2026-11-21T21:55"),
}
REBENCH_COLD_MHZ = 1222  # Entry 8: "cold 1355.43 img/s at 1222 MHz"
LEDGER_P1_THERMAL = {"sw_samples": 1821, "samples": 2177, "max_c": 82}  # Entry 8
LEDGER_DET_CHILDLOG = {"p1": (43, 61), "p2": (66, 162)}  # Entry 16: "43 of 61", "66 of 162"


# --------------------------------------------------------------------------- readers


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n") and line.strip():
                out.append(json.loads(line))
    return out


def read_csv_columns(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of ``path`` with only ``columns``; every other cell is dropped at parse time.
    A torn last line (no newline: a live writer mid-append) is ignored."""
    data = path.read_bytes()
    text = data[: data.rfind(b"\n") + 1].decode("utf-8")
    reader = csv.reader(text.splitlines())
    header = next(reader)
    missing = [c for c in columns if c not in header]
    if missing:
        raise SystemExit(f"{path}: no column(s) {missing}")
    idx = [(c, header.index(c)) for c in columns]
    return [{c: row[i] for c, i in idx} for row in reader if row]


def read_csv_all(path: Path) -> list[dict[str, str]]:
    """For the engineering CSVs only (budget, gpu logs, queues): every column."""
    data = path.read_bytes()
    text = data[: data.rfind(b"\n") + 1].decode("utf-8")
    return list(csv.DictReader(text.splitlines()))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fnum(cell: str) -> float | None:
    return None if cell == "" else float(cell)


def median(xs):
    return statistics.median(xs) if xs else None


# --------------------------------------------------------------------------- inventory


class Run:
    def __init__(self, repo: Path, phase: str, queue: str, qrow: dict[str, str]):
        self.phase, self.queue, self.q = phase, queue, qrow
        self.id = qrow["run_id"]
        self.dir = repo / "runs" / self.id
        self.status = read_json(self.dir / "status.json")
        self.events = read_jsonl(self.dir / "events.jsonl")
        meta = self.dir / "meta.json"
        self.meta = read_json(meta) if meta.exists() else None
        cfgp = self.dir / "config.yaml"
        self.cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8")) if cfgp.exists() else None
        self.history = self.status.get("history") or []

    @property
    def uncharged(self) -> bool:
        return self.q["budget_category"] == budget.UNCHARGED

    @property
    def arm(self) -> str | None:
        return self.cfg["arm"]["name"] if self.cfg else None

    @property
    def trains(self) -> bool:
        """A queue train row whose arm trains (Arm R is an eval-only child)."""
        return self.q["kind"] == "train" and self.arm in ("jepa", "sup")

    def kinds(self, kind: str) -> list[dict]:
        return [e for e in self.events if e.get("kind") == kind]


def load_runs(repo: Path) -> list[Run]:
    runs = []
    for phase in PHASES:
        for q in QUEUES[phase]:
            for qrow in read_csv_all(repo / "configs" / "queues" / f"{q}.csv"):
                if phase == "p4" and qrow["run_id"] not in P4_SCOPE:
                    continue
                runs.append(Run(repo, phase, q, qrow))
    return runs


def console_starts(path: Path) -> list[tuple[str, int, str, str]]:
    pat = re.compile(
        r"QUEUE (\S+) - start: (\d+) rows from configs/queues/(\w+)\.csv, commit ([0-9a-f]{40})"
    )
    return [m.groups() for m in map(pat.search, path.read_text().splitlines()) if m]


def smoke_commits(repo: Path, phase: str) -> list[str]:
    pat = re.compile(r"SMOKE \S+ start: .* commit ([0-9a-f]{40})")
    out = []
    for rel in SMOKE_CONSOLES[phase]:
        out += [m.group(1) for m in map(pat.search, (repo / rel).read_text().splitlines()) if m]
    return out


# --------------------------------------------------------------------------- check 1


def patience_for(cap: int) -> int:
    """max(8, ceil(0.1 * cap)), exact integer ceiling."""
    return max(8, -(-cap // 10))


def warmup(spe: int, sched: int) -> tuple[int, int]:
    """(W, W_ep): W = max(3*spe, round_half_up(S/20)) with S = spe*sched; W_ep = ceil(W/spe)."""
    w = max(3 * spe, math.floor(Fraction(spe * sched, 20) + Fraction(1, 2)))
    return w, -(-w // spe)


def rederive(cfg: dict, log: list[dict], cap_gpu_s: float | None, spe: int | None) -> dict:
    """Replay the frozen stopping rules over the logged validation objective (independent of
    ``jepa_mu.train.stopping``; the rules as 02 1.6/A15, 2.2/A26, R11, C G-6, C G-8 state them)."""
    h, arm, kind = cfg["horizon"], cfg["arm"]["name"], cfg["run"]["kind"]
    sweep, hfix, plateau_stop = kind == "sweep", bool(h["hfix"]), bool(h["plateau_stop"])
    sup, mode = arm == "sup", ("max" if arm == "sup" else "min")
    sched, max_steps = int(h["schedule_epochs"]), h["max_steps"]
    pat = patience_for(sched)
    w, wep = warmup(spe, sched) if spe else (None, 3)
    last = int(h["max_epochs"])
    if max_steps is not None:
        last = min(last, -(-max_steps // spe) if spe else 1)
    best = estar = e_p = None
    problems: list[str] = []

    def should(e: int) -> bool:
        return estar is not None and e - estar >= pat and e >= wep + pat

    def reason_at(e: int, cum: float | None, step: int) -> str | None:
        if plateau_stop and not hfix and should(e):
            return "plateau"
        if sup and cap_gpu_s is not None:
            capped = cum >= cap_gpu_s / 4.0 if sweep else cum + (cum / e) / 2.0 >= cap_gpu_s
            if capped:
                return "compute_cap"
        if max_steps is not None and step >= max_steps:
            return "max_steps"
        if e >= last:
            return "hard_ceiling" if sup else "epoch_cap"
        return None

    stop = None
    for i, r in enumerate(log):
        e, step, cum = int(r["epoch"]), int(r["step"]), fnum(r["gpu_s_cum"])
        if e != i + 1:
            problems.append(f"row {i + 1} has epoch {e}")
        v = fnum(r["val_metric"])
        reason = reason_at(e, cum, step) if sweep else None
        if sweep and (v is None) != (reason is None):
            problems.append(f"sweep epoch {e}: val {'missing at' if v is None else 'present before'} the stop")
        if not sweep and v is None:
            problems.append(f"epoch {e}: no val_metric")
        if v is not None and not math.isfinite(v):
            stop = (e, "diverged", i)
            break
        frozen = sweep or (hfix and e_p is not None)
        if not frozen and v is not None:
            better = best is None or (v < best * (1.0 - REL) if mode == "min" else v > best * (1.0 + REL))
            if better:
                best, estar = v, e
        if hfix and e_p is None and should(e):
            e_p = e
        if not sweep:
            reason = reason_at(e, cum, step)
        if reason is not None:
            stop = (e, reason, i)
            break
    if stop is None:
        problems.append("no stop rule fires on the logged epochs")
    elif stop[2] != len(log) - 1:
        problems.append(f"{len(log) - 1 - stop[2]} row(s) logged after the derived stop")
    return {
        "stop_epoch": stop[0] if stop else None,
        "stopped_by": stop[1] if stop else None,
        "e_star": estar,
        "e_p": e_p,
        "patience": pat,
        "W": w,
        "W_ep": wep,
        "floor": wep + pat,
        "last_epoch": last,
        "mode": mode,
        "problems": problems,
    }


def steps_per_epoch(run: Run, log: list[dict]) -> tuple[int | None, list[str]]:
    """spe from the log's step column (step_e = e * spe on a run without max_steps), checked
    against the queue's throughput note (grid runs)."""
    issues = []
    h = run.cfg["horizon"]
    spe = None
    if log:
        s1 = int(log[0]["step"])
        if h["max_steps"] is None or s1 < h["max_steps"]:
            spe = s1
    if spe and h["max_steps"] is None:
        bad = [r["epoch"] for r in log if int(r["step"]) != int(r["epoch"]) * spe]
        if bad:
            issues.append(f"step != epoch*spe at epochs {bad[:5]}")
    notes = [e for e in run.kinds("note") if e.get("what") == "throughput"]
    for n in notes:
        if spe is not None and n.get("spe") != spe:
            issues.append(f"throughput note spe {n.get('spe')} != log spe {spe}")
    return spe, issues


def check1(repo: Path, runs: list[Run], results_by_run: dict) -> dict:
    exceptions: list[str] = []
    rows_out: list[dict] = []
    constants: dict[tuple, dict] = {}
    logs: dict[str, list[dict]] = {}
    derived_by_run: dict[str, dict] = {}
    checked = passed = 0
    for run in sorted((r for r in runs if r.trains), key=lambda r: (r.phase, r.id)):
        checked += 1
        errs: list[str] = []
        cfg, h = run.cfg, run.cfg["horizon"]
        log = read_csv_columns(run.dir / "train_log.csv", TRAIN_LOG_ALLOWED)
        logs[run.id] = log
        dpath = repo / "configs" / "derived" / f"{run.id}.json"
        derived = read_json(dpath) if dpath.exists() else {}
        cap = derived.get("compute_cap_gpu_s", cfg.get("compute_cap_gpu_s"))
        spe, issues = steps_per_epoch(run, log)
        errs += issues
        d = rederive(cfg, log, cap, spe)
        derived_by_run[run.id] = d
        errs += d["problems"]
        kind, arm, seed = cfg["run"]["kind"], cfg["arm"]["name"], int(cfg["run"]["seed"])
        # Spec conformance of the frozen horizon (grid rows only; P1 kinds have their own).
        if run.phase != "p1":
            ds, ecap = cfg["dataset"]["slug"], int(cfg["dataset"]["epoch_cap"])
            want = {
                "epoch_cap": G3_CAP[ds],
                "schedule_epochs": ecap,
                "max_epochs": (-(-ecap // 4) if kind == "sweep" else ecap) if arm == "jepa" else 3 * ecap,
                "plateau_stop": kind == "final",
                "hfix": kind == "final" and arm == "jepa" and seed == 0,
            }
            got = {
                "epoch_cap": ecap,
                "schedule_epochs": h["schedule_epochs"],
                "max_epochs": h["max_epochs"],
                "plateau_stop": h["plateau_stop"],
                "hfix": h["hfix"],
            }
            for k in want:
                if want[k] != got[k]:
                    errs.append(f"config {k} = {got[k]}, spec wants {want[k]}")
            if arm == "sup" and cap is None:
                errs.append("Arm S run without compute_cap_gpu_s in configs/derived")
        # Recorded outcome of the stop.
        stops = run.kinds("stop")
        if len(stops) != 1:
            errs.append(f"{len(stops)} stop events")
        st = stops[-1] if stops else {}
        last_e = int(log[-1]["epoch"]) if log else None
        if st.get("epoch") != d["stop_epoch"] or st.get("stopped_by") != d["stopped_by"]:
            errs.append(f"stop event ({st.get('epoch')}, {st.get('stopped_by')}) != derived ({d['stop_epoch']}, {d['stopped_by']})")
        if st.get("best_epoch") != d["e_star"]:
            errs.append(f"stop event best_epoch {st.get('best_epoch')} != derived e* {d['e_star']}")
        logged_best = log[-1]["best_epoch"] if log else ""
        if (int(logged_best) if logged_best != "" else None) != d["e_star"]:
            errs.append(f"train_log best_epoch {logged_best!r} != derived e* {d['e_star']}")
        if last_e != d["stop_epoch"]:
            errs.append(f"last logged epoch {last_e} != derived stop {d['stop_epoch']}")
        exit_cause = run.status.get("exit_cause")
        if exit_cause != f"finished: stopped_by={d['stopped_by']}":
            errs.append(f"status exit_cause {exit_cause!r}")
        if run.status.get("epoch") != d["stop_epoch"]:
            errs.append(f"status epoch {run.status.get('epoch')} != {d['stop_epoch']}")
        # Seed 0's continuation: the plateau decision checkpoint at e_p.
        plateau_ckpts = [c["epoch"] for c in run.kinds("checkpoint") if "plateau" in c.get("reasons", [])]
        if h["hfix"]:
            want_ckpt = [d["e_p"]] if d["e_p"] is not None else []
            if plateau_ckpts != want_ckpt:
                errs.append(f"plateau checkpoint epochs {plateau_ckpts} != derived e_p {want_ckpt}")
        elif plateau_ckpts:
            errs.append(f"plateau checkpoint on a run without hfix: {plateau_ckpts}")
        # results.csv: the (epochs_trained, stopped_by) pairs of the run's rows.
        rec = results_by_run.get(run.id)
        want_pairs = None
        if kind == "final":
            if h["hfix"]:
                want_pairs = {(h["max_epochs"], "epoch_cap")} | (
                    {(d["e_p"], "plateau")} if d["e_p"] is not None else set()
                )
            else:
                want_pairs = {(d["stop_epoch"], d["stopped_by"])}
            got_pairs = {(int(r["epochs_trained"]), r["stopped_by"]) for r in rec or []}
            if got_pairs != want_pairs:
                errs.append(f"results.csv (epochs_trained, stopped_by) {sorted(got_pairs)} != {sorted(want_pairs)}")
        elif rec:
            errs.append("results.csv rows for a run kind that has none")
        key = (run.phase, cfg["dataset"]["slug"], arm, kind if run.phase != "p1" else cfg["run"]["kind"], spe)
        constants.setdefault(key, {
            "phase": run.phase, "dataset": cfg["dataset"]["slug"], "arm": arm,
            "kind": cfg["run"]["kind"], "cap": h["schedule_epochs"], "max_epochs": h["max_epochs"],
            "max_steps": h["max_steps"], "spe": spe, "W": d["W"], "W_ep": d["W_ep"],
            "patience": d["patience"], "floor": d["floor"], "plateau_stop": h["plateau_stop"],
            "n": 0,  # cap_S is per cell: see cap_s_check
        })["n"] += 1
        row = {
            "run_id": run.id, "phase": run.phase, "kind": cfg["run"]["kind"], "arm": arm,
            "seed": seed, "stop_epoch": d["stop_epoch"], "stopped_by": d["stopped_by"],
            "e_star": d["e_star"], "e_p": d["e_p"], "floor": d["floor"], "patience": d["patience"],
            # the warmup floor (e >= W_ep + patience), not e* + patience, set the plateau epoch
            "floor_bound": d["e_star"] is not None and (d["stopped_by"] == "plateau" or d["e_p"] is not None)
            and d["e_star"] + d["patience"] < d["floor"],
            "errors": errs,
        }
        rows_out.append(row)
        if errs:
            exceptions += [f"{run.id}: {e}" for e in errs]
        else:
            passed += 1
    # 1b: cap_S = mean over the three Arm P finals' GPU-s at the primary's stop decision.
    caps = cap_s_check(repo, runs, logs, derived_by_run)
    checked += caps["checked"]
    passed += caps["passed"]
    exceptions += caps["exceptions"]
    return {
        "checked": checked, "passed": passed, "exceptions": exceptions, "rows": rows_out,
        "constants": sorted(constants.values(), key=lambda c: (c["phase"], c["dataset"], c["arm"], c["kind"], c["spe"] or 0)),
        "cap_s": caps,
        "by_phase_reason": dict(sorted(Counter(f"{r['phase']} {r['kind']} {r['stopped_by']}" for r in rows_out).items())),
    }


def cap_s_check(repo: Path, runs: list[Run], logs: dict, derived_by_run: dict) -> dict:
    """RD-C3 / 02 2.2 (A26): cap_S = fmean of the 3 Arm P seeds' GPU-s at the primary's stop
    decision (seed 0: gpu_s_cum of row e_p, else at its stop; seeds 1-2: at their stop), plus
    0 for CPU probes. Compared with configs/derived/<S run>.json, which the cap bench wrote.

    The bench reads the GPU-s as the run records them (12 significant digits): the ``plateau``
    checkpoint event's ``gpu_s`` for seed 0 (its decision at e_p), the ``stop`` event's for the
    others. Each is first checked to be the train_log's ``gpu_s_cum`` at the epoch the replay
    derived (to 1e-10 relative), so the right epoch's GPU-s entered the mean."""
    out, exceptions = [], []
    by_id = {r.id: r for r in runs}
    cells = sorted({(r.phase, r.cfg["run"]["mu_cell"]) for r in runs if r.trains and r.phase != "p1"
                    and r.arm == "sup"})
    for phase, cell in cells:
        ds, bb = cell.split("__")
        xs = []
        for seed in (0, 1, 2):
            rid = f"{phase}-{ds}-{bb}-jepa-s{seed}"
            d, log, run = derived_by_run[rid], logs[rid], by_id[rid]
            e = d["e_p"] if d["e_p"] is not None else d["stop_epoch"]
            plateau = [c for c in run.kinds("checkpoint") if "plateau" in c.get("reasons", [])]
            ev = plateau[0] if (d["e_p"] is not None and plateau) else run.kinds("stop")[-1]
            if ev["epoch"] != e or not math.isclose(ev["gpu_s"], float(log[e - 1]["gpu_s_cum"]), rel_tol=1e-10):
                exceptions.append(f"{rid}: recorded decision GPU-s (epoch {ev['epoch']}) is not the log's at epoch {e}")
            xs.append(float(ev["gpu_s"]))
        want = statistics.fmean(xs)
        s_runs = sorted(r.id for r in runs if r.trains and r.arm == "sup" and r.cfg["run"]["mu_cell"] == cell and r.phase == phase)
        got = {rid: read_json(repo / "configs" / "derived" / f"{rid}.json")["compute_cap_gpu_s"] for rid in s_runs}
        ok = all(v == want for v in got.values())
        if not ok:
            exceptions.append(f"{cell}: derived cap_S {sorted(set(got.values()))} != fmean {want}")
        out.append({"cell": cell, "cap_S": want, "n_S_runs": len(s_runs), "exact": ok,
                    "max_abs_diff": max(abs(v - want) for v in got.values())})
    passed = sum(c["exact"] for c in out) - len({x.split(":")[0] for x in exceptions if "recorded decision" in x})
    return {"cells": out, "checked": len(out), "passed": passed, "exceptions": exceptions}


# --------------------------------------------------------------------------- check 2


def attempt_segments(events: list[dict]) -> dict[int, list[dict]]:
    """Events grouped by the attempt whose attempt_start precedes them."""
    seg: dict[int, list[dict]] = defaultdict(list)
    cur = 0
    for ev in events:
        if ev.get("kind") == "attempt_start":
            cur = int(ev["attempt"])
        seg[cur].append(ev)
    return seg


def check2(runs: list[Run], budget_rows: list[dict], queue_commit: dict) -> dict:
    exceptions, details = [], []
    multi = [r for r in runs if len(r.history) > 1]
    resumes_total = sum(len(r.kinds("resume")) for r in runs)
    fresh_drops = [(r.id, e) for r in runs for e in r.kinds("note") if "dropped rows" in str(e.get("what"))]
    checked = passed = 0
    by_key = {(b["run_id"], int(b["attempt"])): b for b in budget_rows}
    for run in sorted(multi, key=lambda r: r.id):
        seg = attempt_segments(run.events)
        log = read_csv_columns(run.dir / "train_log.csv", TRAIN_LOG_ALLOWED) if (run.dir / "train_log.csv").exists() else []
        epochs = [int(r["epoch"]) for r in log]
        for k in range(2, len(run.history) + 1):
            checked += 1
            errs = []
            res = [e for e in seg[k] if e.get("kind") == "resume"]
            if len(res) != 1:
                errs.append(f"attempt {k}: {len(res)} resume events")
                exceptions += [f"{run.id}: {x}" for x in errs]
                continue
            ev = res[0]
            prior_ckpts = [e for a in range(1, k) for e in seg[a] if e.get("kind") == "checkpoint"]
            src = prior_ckpts[-1] if ev["loaded_from"] == "last" else (prior_ckpts[-2] if len(prior_ckpts) > 1 else None)
            if src is None or (src["epoch"], src["step"], src["gpu_s"]) != (ev["epoch"], ev["step"], ev["gpu_s"]):
                errs.append(f"resume point {ev['epoch']}/{ev['step']} != the prior attempt's {ev['loaded_from']} checkpoint {src and (src['epoch'], src['step'])}")
            dropped = ev["dropped_train_log_epochs"]
            if dropped and dropped != list(range(ev["epoch"] + 1, dropped[-1] + 1)):
                errs.append(f"dropped epochs not contiguous from {ev['epoch'] + 1}: {dropped[:3]}...")
            if any(s <= (ev["snapshot_cursor"] or -1) for s in ev["dropped_mediator_steps"]):
                errs.append("a dropped mediator step is at or before the snapshot cursor")
            if epochs != list(range(1, len(epochs) + 1)):
                dup = [e for e, n in Counter(epochs).items() if n > 1]
                errs.append(f"train_log epochs not 1..N (duplicates {dup[:5]})")
            if dropped and epochs and epochs[-1] < dropped[-1]:
                errs.append("the replay did not re-log every dropped epoch")
            if ev["code_commit"] != ev["code_commit_saved"]:
                errs.append(f"code_commit {ev['code_commit'][:7]} != saved {ev['code_commit_saved'][:7]}")
            if ev["code_commit"] != queue_commit[run.queue]:
                errs.append(f"resume commit {ev['code_commit'][:7]} != queue start commit")
            starts = {s["attempt"]: s for s in (run.meta or {}).get("starts", [])}
            if starts.get(k, {}).get("code_commit") != ev["code_commit"]:
                errs.append("meta.json starts[] commit differs for the resumed attempt")
            # Corroboration, not a pass criterion: the earlier attempt's charged CUDA-s is its
            # last heartbeat (beats are throttled to 60 s, as of an epoch boundary), so it should
            # sit at or a little below the re-logged GPU-s that attempt had metered by the last
            # dropped epoch: gpu_s_cum(max dropped) - gpu_s at that attempt's own start.
            b_prev = by_key.get((run.id, k - 1))
            prev_res = [e for e in seg[k - 1] if e.get("kind") == "resume"]
            prev_start_gpu = float(prev_res[0]["gpu_s"]) if prev_res else 0.0
            relogged = (float(log[dropped[-1] - 1]["gpu_s_cum"]) - prev_start_gpu
                        if dropped and len(log) >= dropped[-1] else None)
            details.append({
                "run_id": run.id, "attempt": k, "loaded_from": ev["loaded_from"],
                "resume_epoch": ev["epoch"], "resume_step": ev["step"],
                "dropped": f"{dropped[0]}-{dropped[-1]} ({len(dropped)})" if dropped else "none",
                "final_log_epochs": len(epochs), "commit": ev["code_commit"][:7],
                "prev_attempt_cuda_gpu_s": float(b_prev["cuda_gpu_s"]) if b_prev else None,
                "relogged_gpu_s_by_last_dropped_epoch": relogged, "errors": errs,
            })
            if errs:
                exceptions += [f"{run.id} attempt {k}: {x}" for x in errs]
            else:
                passed += 1
    return {
        "checked": checked, "passed": passed, "exceptions": exceptions, "details": details,
        "multi_attempt_runs": [r.id for r in sorted(multi, key=lambda r: r.id)],
        "resume_events_in_scope": resumes_total, "fresh_start_drop_notes": fresh_drops,
    }


# --------------------------------------------------------------------------- check 3


def check3(repo: Path, runs: list[Run], budget_rows: list[dict], queue_commit: dict, smoke: dict,
           tmp: Path) -> dict:
    exceptions = []
    by_key = defaultdict(list)
    for b in budget_rows:
        by_key[(b["run_id"], int(b["attempt"]))].append(b)
    attempts_checked = attempts_ok = 0
    # (a) every attempt of every charged in-scope queue row has exactly one row, matching.
    for run in sorted(runs, key=lambda r: r.id):
        if run.uncharged:
            continue
        for h in run.history:
            attempts_checked += 1
            k = int(h["attempt"])
            rows = by_key.get((run.id, k), [])
            errs = []
            if len(rows) != 1:
                errs.append(f"{len(rows)} budget rows")
            else:
                b = rows[0]
                useful = h["state"] == "done" or bool(h.get("progress"))
                want_cat = run.q["budget_category"] if useful else "reserve/lost"
                if b["category"] != want_cat:
                    errs.append(f"category {b['category']} != {want_cat}")
                if b["outcome"] != h["outcome"]:
                    errs.append(f"outcome {b['outcome']} != status {h['outcome']}")
                # status.json stores floats to 12 significant digits, the ledger in full.
                if run.id != "p1-rebench" and not math.isclose(
                    float(b["wall_s"]), float(h["wall_s"]), rel_tol=1e-10, abs_tol=1e-6
                ):
                    errs.append(f"wall_s {b['wall_s']} != status {h['wall_s']}")
                if b["code_commit"] != queue_commit[run.queue]:
                    errs.append(f"code_commit {b['code_commit'][:7]} != queue start commit")
                if b["category"] not in budget.CATEGORIES:
                    errs.append(f"unknown category {b['category']}")
            if errs:
                exceptions += [f"{run.id} attempt {k}: {e}" for e in errs]
            else:
                attempts_ok += 1
    # (b) no orphan rows: every in-scope budget row is a queue attempt or a phase-smoke row.
    attempt_keys = {(r.id, int(h["attempt"])) for r in runs for h in r.history}
    scope_ids = {r.id for r in runs} | {f"{p}-smoke" for p in PHASES}
    orphans = [f"{b['run_id']}#{b['attempt']}" for b in budget_rows if b["run_id"] in scope_ids
               and not b["run_id"].endswith("-smoke") and (b["run_id"], int(b["attempt"])) not in attempt_keys]
    exceptions += [f"orphan budget row {o}" for o in orphans]
    smoke_rows = [b for b in budget_rows if b["run_id"].endswith("-smoke")]
    smoke_bad = [f"{b['run_id']}#{b['attempt']}" for b in smoke_rows
                 if b["category"] != "reserve/phase-smoke" or b["code_commit"] not in smoke[b["run_id"][:2]]]
    exceptions += [f"phase-smoke row {s}: category or commit off" for s in smoke_bad]
    # (c) the queue's categories are runner.budget.category_for's (grid train rows).
    cat_checked = cat_ok = 0
    for run in sorted(runs, key=lambda r: r.id):
        if run.phase == "p1" or run.q["kind"] != "train":
            continue
        cat_checked += 1
        c = run.cfg
        want = budget.category_for(c["run"]["kind"], c["arm"]["name"], c["dataset"]["domain"], c["dataset"]["slug"])
        if run.q["budget_category"] != want:
            exceptions.append(f"{run.id}: queue category {run.q['budget_category']} != category_for {want}")
        else:
            cat_ok += 1
    # (d) uncharged rows: no budget row, status cuda_gpu_s 0, an uncharged_row note per attempt.
    unch = [r for r in runs if r.uncharged]
    unch_ok = 0
    for run in sorted(unch, key=lambda r: r.id):
        errs = []
        if any(b["run_id"] == run.id for b in budget_rows):
            errs.append("has a budget row")
        if run.status.get("cuda_gpu_s") not in (0, 0.0):
            errs.append(f"status cuda_gpu_s {run.status.get('cuda_gpu_s')}")
        notes = {e["attempt"] for e in run.kinds("note") if e.get("what") == "uncharged_row"}
        if notes != {int(h["attempt"]) for h in run.history}:
            errs.append("uncharged_row notes do not cover every attempt")
        if errs:
            exceptions += [f"{run.id}: {e}" for e in errs]
        else:
            unch_ok += 1
    zero_cuda = Counter(b["category"] for b in budget_rows if float(b["cuda_gpu_s"]) == 0.0)
    # (e) per-phase totals against the ledger, through runner.budget.spent_h on filtered copies.
    def phase_of(rid: str) -> str:
        return rid.split("-", 1)[0]

    in_scope = [b for b in budget_rows if phase_of(b["run_id"]) in ("p1", "p2", "p3")
                or b["run_id"] in P4_SCOPE or b["run_id"] == "p4-smoke"]
    header = list(budget.BUDGET_COLUMNS)
    seq = itertools.count()

    def spent(rows: list[dict], prefix: str = "") -> float:
        path = tmp / f"budget-{next(seq)}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return budget.spent_h(path, prefix)

    def cats(rows: list[dict]) -> dict[str, float]:
        return {c: spent(rows, c) for c in sorted({r["category"] for r in rows})}

    p1 = [b for b in in_scope if phase_of(b["run_id"]) == "p1"]
    p2 = [b for b in in_scope if phase_of(b["run_id"]) == "p2"]
    p3 = [b for b in in_scope if phase_of(b["run_id"]) == "p3"]
    p4 = [b for b in in_scope if phase_of(b["run_id"]) == "p4"]
    p3_smoke = sorted((b for b in p3 if b["run_id"] == "p3-smoke"), key=lambda b: int(b["attempt"]))
    # Entry 15's weekly block was rendered at about 14:52Z, during the P3 smoke (its thermal
    # window ends 14:51Z): the smoke rows that had ended by then are in its total.
    p3_smoke_first2 = [b for b in p3_smoke if b["end_utc"] < "2026-11-21T14:52:00"]
    recon = {
        "p1_total": spent(p1),
        "p1_by_category": cats(p1),
        "p2_phase_total": spent(p2),
        "p3_phase_total": spent(p3),
        "p4_scope_total": spent(p4),
        "p4_by_category": cats(p4),
        "cum_p1_p2": spent(p1 + p2),
        "cum_p1_p2_plus_p3smoke_before_1452": spent(p1 + p2 + p3_smoke_first2),
        "p3smoke_rows_before_1452": [f"#{b['attempt']} {float(b['wall_s']):.3f} s" for b in p3_smoke_first2],
        "cum_p1_p2_plus_p3smoke_before_1452_by_cat": cats(p1 + p2 + p3_smoke_first2),
        "cum_p1_p3": spent(p1 + p2 + p3),
        "cum_p1_p3_by_cat": cats(p1 + p2 + p3),
    }
    rec_ex = []
    def cmp(name, got, want):
        if round(got, 3) != round(want, 3):
            rec_ex.append(f"{name}: audit {got:.4f} h vs ledger {want:.3f} h")
    cmp("Entry 8 P1 total", recon["p1_total"], LEDGER_P1_TOTAL)
    for c, v in LEDGER_P1_BY_CATEGORY.items():
        cmp(f"Entry 8 {c}", recon["p1_by_category"].get(c, 0.0), v)
    cmp("Entry 15 checklist spent", recon["cum_p1_p2"], LEDGER_P2_SPENT)
    cmp("Entry 15 weekly total", recon["cum_p1_p2_plus_p3smoke_before_1452"], LEDGER_P2_WEEKLY_TOTAL)
    for c, v in LEDGER_P2_WEEKLY.items():
        cmp(f"Entry 15 weekly {c}", recon["cum_p1_p2_plus_p3smoke_before_1452_by_cat"].get(c, 0.0), v)
    cmp("Entry 16 spent", recon["cum_p1_p3"], LEDGER_P3_SPENT)
    for c, v in LEDGER_P3_WEEKLY.items():
        cmp(f"Entry 16 weekly {c}", recon["cum_p1_p3_by_cat"].get(c, 0.0), v)
    n_recon = 2 + len(LEDGER_P1_BY_CATEGORY) + 1 + len(LEDGER_P2_WEEKLY) + 1 + len(LEDGER_P3_WEEKLY)
    exceptions += rec_ex
    return {
        "attempts_checked": attempts_checked, "attempts_ok": attempts_ok,
        "orphans": orphans, "smoke_rows": len(smoke_rows), "smoke_bad": smoke_bad,
        "category_for_checked": cat_checked, "category_for_ok": cat_ok,
        "uncharged_checked": len(unch), "uncharged_ok": unch_ok,
        "zero_cuda_rows_by_category": dict(sorted(zero_cuda.items())),
        "reconciliation": recon, "reconciliation_checked": n_recon,
        "reconciliation_ok": n_recon - len(rec_ex),
        "checked": attempts_checked + cat_checked + len(unch) + n_recon + len(smoke_rows),
        "passed": attempts_ok + cat_ok + unch_ok + (n_recon - len(rec_ex)) + len(smoke_rows) - len(smoke_bad),
        "exceptions": exceptions,
    }


# --------------------------------------------------------------------------- check 4


def check4(repo: Path, runs: list[Run], results_by_run: dict, queue_commit: dict, starts: dict) -> dict:
    exceptions = []
    base = read_json(repo / "results" / "env_baseline.json")
    cohort = {"p1": base["replaces"]["fingerprint"], "p2": base["fingerprint"],
              "p3": base["fingerprint"], "p4": base["fingerprint"]}
    manifests = {}
    for p in PHASES:
        m = {}
        for line in (repo / "configs" / "runs" / f"MANIFEST-{p}.sha256").read_text().splitlines():
            h, path = line.split(maxsplit=1)
            m[path.strip()] = h
        manifests[p] = m
    pinned = {}
    for line in (repo / "prereg" / "MANIFEST-v1.1.sha256").read_text().splitlines():
        h, path = line.split(maxsplit=1)
        pinned[path.strip()] = h
    chain = {}
    for p in PHASES:
        rel = f"configs/runs/MANIFEST-{p}.sha256"
        chain[rel] = {"sha256": sha256_file(repo / rel)[:12], "pinned_in_v1.1": pinned.get(rel) == sha256_file(repo / rel) if rel in pinned else None}
        for q in QUEUES[p]:
            relq = f"configs/queues/{q}.csv"
            chain[relq] = {"sha256": sha256_file(repo / relq)[:12], "pinned_in_v1.1": pinned.get(relq) == sha256_file(repo / relq) if relq in pinned else None}
    for k, v in chain.items():
        if v["pinned_in_v1.1"] is False:
            exceptions.append(f"{k}: sha256 differs from prereg/MANIFEST-v1.1")
    per_phase = {}
    checked = passed = 0
    for p in PHASES:
        commits, fps, n, ok = Counter(), Counter(), 0, 0
        for run in sorted((r for r in runs if r.phase == p), key=lambda r: r.id):
            n += 1
            errs = []
            qc = queue_commit[run.queue]
            ev_commits = {e.get("commit") for e in run.kinds("attempt_start")}
            if ev_commits != {qc}:
                errs.append(f"attempt_start commits {sorted(c[:7] for c in ev_commits if c)}")
            if run.meta is not None:
                mc = {run.meta["code_commit"]} | {s["code_commit"] for s in run.meta.get("starts", [])}
                fp = {run.meta["env_fingerprint"]} | {s["env_fingerprint"] for s in run.meta.get("starts", [])}
                commits.update(mc)
                fps.update(fp)
                if mc != {qc}:
                    errs.append(f"meta code_commit {sorted(c[:7] for c in mc)} != queue {qc[:7]}")
                if fp != {cohort[p]}:
                    errs.append(f"env_fingerprint {sorted(fp)} != baseline {cohort[p]}")
                want_fields = dict(base["fields"])
                if p == "p1":
                    want_fields["cpu_probe_threads"] = None
                if run.meta.get("env_fields") != want_fields:
                    errs.append("meta env_fields differ from the recorded baseline's fields")
                rel = f"configs/runs/{run.id}.yaml"
                mh = manifests[p].get(rel)
                frozen = repo / rel
                if mh is None:
                    errs.append("config not in the phase manifest")
                else:
                    if sha256_file(frozen) != mh:
                        errs.append("configs/runs/<id>.yaml sha256 != manifest")
                    if sha256_file(run.dir / "config.yaml") != mh:
                        errs.append("runs/<id>/config.yaml sha256 != manifest")
                dpath = repo / "configs" / "derived" / f"{run.id}.json"
                blob = frozen.read_bytes() + (b"\0" + dpath.read_bytes() if dpath.exists() else b"")
                want_hash = hashlib.sha256(blob).hexdigest()[:12]
                if run.meta["config_hash"] != want_hash:
                    errs.append(f"meta config_hash {run.meta['config_hash']} != identity {want_hash}")
            elif run.q["kind"] == "train":
                errs.append("train row without meta.json")
            for r in results_by_run.get(run.id, []):
                if r["code_commit"] != qc or r["env_fingerprint"] != cohort[p] or (
                    run.meta and r["config_hash"] != run.meta["config_hash"]
                ):
                    errs.append("results.csv provenance columns differ")
                    break
            if errs:
                exceptions += [f"{run.id}: {e}" for e in errs]
            else:
                ok += 1
        checked += n
        passed += ok
        per_phase[p] = {
            "rows": n, "ok": ok,
            "queue_start_commits": {q: sorted({s[3] for s in starts[q]}) for q in QUEUES[p]},
            "queue_sessions": {q: len(starts[q]) for q in QUEUES[p]},
            "meta_commits": dict(commits), "env_fingerprints": dict(fps), "baseline": cohort[p],
            "results_rows": sum(len(results_by_run.get(r.id, [])) for r in runs if r.phase == p),
        }
    return {"checked": checked, "passed": passed, "exceptions": exceptions, "per_phase": per_phase,
            "chain": chain}


# --------------------------------------------------------------------------- check 5


def check5(runs: list[Run]) -> dict:
    exceptions = []
    collected = [r for r in runs if r.kinds("gc")]
    grid_collected = [r for r in collected if r.phase != "p1"]
    gc_bytes = 0
    on_disk = 0
    kept_bytes = 0
    ok = 0
    kept_counts = Counter()
    for run in sorted(grid_collected, key=lambda r: r.id):
        errs = []
        ck = run.dir / "ckpt"
        listing = sorted(p.name for p in ck.iterdir()) if ck.exists() else []
        bad = [n for n in listing if n in GC_FORBIDDEN]
        if bad:
            errs.append(f"ckpt/ still has {bad}")
        if run.status.get("state") != "gc":
            errs.append(f"status state {run.status.get('state')}")
        for ev in run.kinds("gc"):
            gc_bytes += int(ev.get("bytes", 0))
        for n in GC_KEPT:
            if (run.dir / n).exists():
                kept_counts[n] += 1
                kept_bytes += (run.dir / n).stat().st_size
        if not (run.dir / "primary.pt").exists():
            errs.append("primary.pt missing")
        if run.cfg and run.cfg["horizon"]["hfix"] and not (run.dir / "hfix.pt").exists():
            errs.append("hfix.pt missing on a continuing run")
        on_disk += sum(p.stat().st_size for p in run.dir.rglob("*") if p.is_file())
        if errs:
            exceptions += [f"{run.id}: {e}" for e in errs]
        else:
            ok += 1
    should_be_collected = [r.id for r in runs if r.q["kind"] == "train" and r.phase != "p1"
                           and r.cfg["run"]["kind"] in ("final", "rand") and not r.kinds("gc")]
    exceptions += [f"{rid}: final/rand run without a gc event" for rid in sorted(should_be_collected)]
    sweeps = [r for r in runs if r.trains and r.phase != "p1" and r.cfg["run"]["kind"] == "sweep"]
    sweep_with_gc = [r.id for r in sweeps if r.kinds("gc")]
    exceptions += [f"{rid}: a sweep point was collected" for rid in sweep_with_gc]
    sweep_last = sum((r.dir / "ckpt" / "last.pt").exists() for r in sweeps)
    sweep_bytes = sum(p.stat().st_size for r in sweeps for p in r.dir.rglob("*") if p.is_file())
    p1 = [r for r in runs if r.phase == "p1" and r.q["kind"] == "train"]
    p1_listing = Counter(n for r in p1 for n in (sorted(p.name for p in (r.dir / "ckpt").iterdir()) if (r.dir / "ckpt").exists() else []))
    p1_gc = Counter(tuple(sorted({Path(x).name for e in r.kinds("gc") for x in e.get("paths", [])})) for r in p1 if r.kinds("gc"))
    return {
        "checked": len(grid_collected) + len(should_be_collected), "passed": ok,
        "exceptions": exceptions, "collected": len(grid_collected),
        "collected_by_phase": dict(sorted(Counter(r.phase for r in grid_collected).items())),
        "gc_bytes_freed": gc_bytes, "collected_dirs_bytes_now": on_disk, "kept_pt_bytes": kept_bytes,
        "kept_counts": dict(kept_counts), "sweeps": len(sweeps), "sweeps_with_last_pt": sweep_last,
        "sweep_dirs_bytes_now": sweep_bytes, "p1_ckpt_listing": dict(p1_listing),
        "p1_gc_events": {"+".join(k): v for k, v in p1_gc.items()},
    }


# --------------------------------------------------------------------------- check 6


def has_attention(run: Run) -> bool:
    """A training run whose backward runs SDPA: every Arm P run (the predictor is a transformer
    on every backbone) and Arm S on b1 (ViT trunk). Arm R never runs a backward."""
    if not run.trains:
        return False
    return run.arm == "jepa" or run.cfg["backbone"]["trunk"]["kind"] == "vit"


def check6(runs: list[Run]) -> dict:
    per_phase = {}
    exceptions = []
    for p in PHASES:
        rs = sorted((r for r in runs if r.phase == p), key=lambda r: r.id)
        counts = Counter()
        att_runs = [r for r in rs if has_attention(r)]
        flash_runs = set()
        for r in rs:
            log = r.dir / "child.log"
            text = log.read_text(errors="replace") if log.exists() else ""
            for k, msg in ATTENTION_MSGS.items():
                if msg in text:
                    counts[k] += 1
                    if k == "flash":
                        flash_runs.add(r.id)
            if GENERIC_MSG in text:
                counts["generic"] += 1
        det_events = sum(len(r.kinds("determinism_warning")) for r in rs)
        att_ids = {r.id for r in att_runs}
        per_phase[p] = {
            "run_dirs": len(rs), "training_runs": sum(r.trains for r in rs),
            "attention_training_runs": len(att_runs),
            **{k: counts.get(k, 0) for k in (*ATTENTION_MSGS, "generic")},
            "determinism_warning_events": det_events,
            "flash_outside_attention_runs": sorted(flash_runs - att_ids),
            "attention_runs_without_flash": sorted(att_ids - flash_runs),
        }
        if det_events:
            exceptions.append(f"{p}: {det_events} determinism_warning events (expected 0 before the fix)")
        if p in LEDGER_DET_CHILDLOG and (counts["flash"], len(rs)) != LEDGER_DET_CHILDLOG[p]:
            exceptions.append(f"{p}: flash message in {counts['flash']} of {len(rs)} child.logs; Entry 16 says {LEDGER_DET_CHILDLOG[p][0]} of {LEDGER_DET_CHILDLOG[p][1]}")
        if p == "p3" and per_phase[p]["attention_runs_without_flash"]:
            exceptions.append(f"p3: attention runs without the message: {per_phase[p]['attention_runs_without_flash']}")
    # One item per phase: 0 determinism_warning events, and the child.log counts as recorded.
    failed = {e.split(":")[0] for e in exceptions}
    return {"checked": len(PHASES), "passed": len(PHASES) - len(failed),
            "exceptions": exceptions, "per_phase": per_phase}


# --------------------------------------------------------------------------- check 7


def busy(r: dict) -> bool:
    return r["utilization_gpu"] != "" and float(r["utilization_gpu"]) >= 50  # gpu_log K16


def thermal(rows: list[dict]) -> tuple[float | None, int | None]:
    b = [r for r in rows if busy(r)]
    if not b:
        return None, None
    thr = sum(1 for r in b if r["sw_thermal_slowdown"] == "1" or r["hw_thermal_slowdown"] == "1")
    clocks = [float(r["clocks_sm_mhz"]) for r in b if r["clocks_sm_mhz"] != ""]
    return 100.0 * thr / len(b), (round(statistics.median(clocks)) if clocks else None)


def train_window_thermal(run: Run) -> tuple[float | None, int | None]:
    """The run's thermal summary over its own gpu_log.csv samples up to meta.json ``end_utc``
    (the training child's end; the GPU eval stage that follows is outside it). This window
    reproduces results.csv's cells exactly (the summary is written when training ends)."""
    g = run.dir / "gpu_log.csv"
    if not g.exists() or run.meta is None:
        return None, None
    end = run.meta["end_utc"]
    return thermal([r for r in read_csv_all(g) if r["timestamp_utc"] <= end])


def check7(repo: Path, runs: list[Run], results_by_run: dict) -> dict:
    exceptions = []
    per_phase = {}
    mism = []
    empty_cells: dict[str, list[str]] = {}
    no_busy: dict[str, list[str]] = {}
    for p in PHASES:
        vals = []
        res_vals = []
        empty = []
        no_busy[p] = []
        for r in sorted((x for x in runs if x.phase == p and x.trains), key=lambda x: x.id):
            tp, clk = train_window_thermal(r)
            if tp is None:  # a run shorter than the 10 s cadence's first busy sample
                no_busy[p].append(r.id)
                continue
            vals.append((tp, clk))
        # results.csv thermal cells (finals and Arm R), checked against the run's gpu_log.csv.
        for r in sorted((x for x in runs if x.phase == p and x.q["kind"] == "train"), key=lambda x: x.id):
            rec = results_by_run.get(r.id)
            if not rec:
                continue
            rt = {(x["throttle_pct"], x["median_sm_clock_mhz"]) for x in rec}
            if len(rt) != 1:
                mism.append(f"{r.id}: results.csv thermal not constant over its rows")
            rtp, rclk = next(iter(rt))
            if rtp == "" or rclk == "":
                empty.append(f"{r.id} ({r.arm})")
                continue
            res_vals.append((float(rtp), int(rclk)))
            tp, clk = train_window_thermal(r)
            # results.csv prints throttle_pct to 12 significant digits
            if tp is None or abs(float(rtp) - tp) > 1e-6 or int(rclk) != clk:
                mism.append(f"{r.id}: results.csv ({rtp}, {rclk}) vs gpu_log.csv ({tp}, {clk})")
        empty_cells[p] = empty
        if any(not e.endswith("(rand)") for e in empty):
            mism.append(f"{p}: a trained run has empty thermal cells in results.csv")
        tps = [v[0] for v in vals]
        clks = [v[1] for v in vals]
        per_phase[p] = {
            "runs": len(vals), "runs_without_busy_sample": no_busy[p],
            "results_empty_thermal": len(empty),
            "results_empty_thermal_arms": dict(Counter(e.split("(")[1].rstrip(")") for e in empty)),
            "throttle_pct_min": min(tps) if tps else None, "throttle_pct_median": median(tps),
            "throttle_pct_max": max(tps) if tps else None,
            "sm_clock_min": min(clks) if clks else None, "sm_clock_median": median(clks),
            "results_rows_runs": len(res_vals),
            "results_throttle_min": min((v[0] for v in res_vals), default=None),
            "results_throttle_median": median([v[0] for v in res_vals]),
            "results_clock_min": min((v[1] for v in res_vals), default=None),
            "results_clock_median": median([v[1] for v in res_vals]),
        }
    exceptions += mism
    # Throughput verdicts: the queue consoles (each line once: the main console holds every
    # session) and the queue's own `throughput` note events, which must agree.
    pat = re.compile(r"QUEUE \S+ (\S+) throughput (\w+): \{'ratio': ([0-9.eE+-]+|nan), .*'halt': (\w+)\}")
    tput = {}
    for p in PHASES:
        lines = []
        for q in QUEUES[p]:
            for line in (repo / CONSOLES[q]).read_text().splitlines():
                m = pat.search(line)
                if m and (p != "p4" or m.group(1) in P4_SCOPE):
                    lines.append(m.groups())
        ratios = [float(x[2]) for x in lines]
        notes = [e for r in runs if r.phase == p for e in r.kinds("note") if e.get("what") == "throughput"]
        nratios = sorted(float(e["ratio"]) for e in notes)
        alerts = [(r.id, e.get("ratio")) for r in runs if r.phase == p for e in r.kinds("throughput_alert")]
        halts = [x for x in lines if x[3] != "False" or x[1] != "ok"]
        # the note event stores the ratio to 12 significant digits, the console in full
        agree = len(nratios) == len(ratios) and all(
            math.isclose(a, b, rel_tol=1e-10) for a, b in zip(sorted(ratios), nratios, strict=True)
        )
        tput[p] = {
            "checks": len(lines), "min": min(ratios) if ratios else None,
            "max": max(ratios) if ratios else None, "median": median(ratios),
            "median_low": statistics.median_low(ratios) if ratios else None,
            "below_0.75": sum(x < 0.75 for x in ratios), "halts": len(halts),
            "note_events": len(notes), "notes_match_console": agree,
            "throughput_alert_events": alerts,
        }
        if not agree:
            exceptions.append(f"{p}: console throughput lines and note events differ")
        if halts or any(x < 0.75 for x in ratios):
            exceptions.append(f"{p}: a throughput check failed")
        led = LEDGER_THROUGHPUT.get(p)
        if led:
            got = {"checks": len(lines), "min": round(min(ratios), 3), "max": round(max(ratios), 3),
                   "median": round(median(ratios), 3)}
            if got != led:
                exceptions.append(f"{p}: throughput {got} vs ledger {led}")
    # The weekly thermal blocks of Entries 15 and 16 from results/gpu_log_all.csv.
    allg = read_csv_all(repo / "results" / "gpu_log_all.csv")
    weekly = {}
    for name, w in LEDGER_WEEKLY_THERMAL.items():
        res = {}
        for label, end in zip(("end minute excluded", "end minute included"), WEEKLY_WINDOW_ENDS[name], strict=True):
            start = f"2026-11-{int(w['end'][8:10]) - 7:02d}{w['end'][10:]}"  # 7 days before
            s = [r for r in allg if start <= r["timestamp_utc"][:16] < end]
            b = [r for r in s if busy(r)]
            thr = sum(1 for r in b if r["sw_thermal_slowdown"] == "1" or r["hw_thermal_slowdown"] == "1")
            clk = statistics.median(float(r["clocks_sm_mhz"]) for r in b)
            res[label] = {"window": f"[{start}, {end})", "busy": len(b), "throttled_min": round(thr * 10 / 60, 4),
                          "derate": round(clk / REBENCH_COLD_MHZ, 4)}
        weekly[name] = {"ledger": w, "audit": res}
        match = any(v["busy"] == w["busy"] and v["throttled_min"] == w["throttled_min"]
                    and v["derate"] == w["derate"] for v in res.values())
        if not match:
            exceptions.append(f"weekly thermal {name}: no window reproduces the ledger ({res})")
    # Entry 8's whole-of-P1 thermal sentence, from gpu_log_all.csv over the P1 queue window.
    s = [r for r in allg if "2026-11-19T21:02:27" <= r["timestamp_utc"] < "2026-11-20T04:24:11"]
    p1t = {"samples": len(s), "busy": sum(busy(r) for r in s),
           "sw_samples": sum(r["sw_thermal_slowdown"] == "1" for r in s),
           "hw_samples": sum(r["hw_thermal_slowdown"] == "1" for r in s),
           "max_c": max(int(r["temperature_gpu"]) for r in s if r["temperature_gpu"]),
           "ac_offline_samples": sum(r["ac_online"] != "1" for r in s)}
    if (p1t["sw_samples"], p1t["samples"], p1t["max_c"]) != (
            LEDGER_P1_THERMAL["sw_samples"], LEDGER_P1_THERMAL["samples"], LEDGER_P1_THERMAL["max_c"]):
        exceptions.append(f"Entry 8 P1 thermal ({LEDGER_P1_THERMAL}) not reproduced from gpu_log_all.csv over the P1 queue window ({p1t})")
    # Items: each run's results.csv thermal cells against its gpu_log.csv; each phase's throughput
    # verdicts; the two weekly blocks; Entry 8's P1 sentence. One exception fails one item.
    checked = sum(v["results_rows_runs"] for v in per_phase.values()) + len(PHASES) + len(LEDGER_WEEKLY_THERMAL) + 1
    return {"checked": checked, "passed": checked - len(exceptions), "exceptions": exceptions,
            "per_phase": per_phase, "throughput": tput, "weekly": weekly, "p1_thermal": p1t}


# --------------------------------------------------------------------------- main


def mutation_test(repo: Path, runs: list[Run], results_by_run: dict) -> dict:
    """Perturb one clause of the frozen plateau rule at a time and count the runs the replay
    then fails. A check that still passes everything under a wrong rule would prove nothing."""
    global REL, patience_for, warmup
    orig = (REL, patience_for, warmup)
    out = {"baseline": check1(repo, runs, results_by_run)["passed"]}
    perturb = {
        "REL = 0 (any gain resets e*)": lambda: (0.0, orig[1], orig[2]),
        "REL = 1e-2": lambda: (1e-2, orig[1], orig[2]),
        "patience + 1": lambda: (orig[0], lambda c: orig[1](c) + 1, orig[2]),
        "no warmup floor (W_ep = 0)": lambda: (orig[0], orig[1], lambda s, c: (0, 0)),
    }
    try:
        for name, make in perturb.items():
            REL, patience_for, warmup = make()
            r = check1(repo, runs, results_by_run)
            out[name] = {"checked": r["checked"], "failing": r["checked"] - r["passed"]}
    finally:
        REL, patience_for, warmup = orig
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--json", type=Path, default=None, help="write the results here (outside the repo)")
    ap.add_argument("--tmp", type=Path, default=None, help="parent of the scratch directory (outside the repo)")
    ap.add_argument("--mutation-test", action="store_true")
    args = ap.parse_args()
    repo = args.repo.resolve()
    for opt in (args.json, args.tmp):
        if opt is not None and (repo == opt.resolve() or repo in opt.resolve().parents):
            raise SystemExit("--json/--tmp must be outside the repository (the audit is read-only on it)")
    runs = load_runs(repo)
    # P4 scope guard: the pinned rows must be done; report any later done rows, never audit them.
    p4_state = {r.id: r.status.get("state") for r in runs if r.phase == "p4"}
    p4_bad = [rid for rid, s in p4_state.items() if s not in ("done", "gc")]
    if p4_bad:
        raise SystemExit(f"pinned P4 rows not done: {p4_bad}")
    p4_more = sorted(
        q["run_id"] for q in read_csv_all(repo / "configs/queues/p4a.csv")
        if q["run_id"] not in P4_SCOPE and (repo / "runs" / q["run_id"] / "status.json").exists()
        and read_json(repo / "runs" / q["run_id"] / "status.json").get("state") in ("done", "gc")
    )
    starts = {q: console_starts(repo / CONSOLES[q]) for qs in QUEUES.values() for q in qs}
    queue_commit = {}
    for q, ss in starts.items():
        cs = {s[3] for s in ss}
        if len(cs) != 1:
            raise SystemExit(f"{q}: queue sessions started on {cs}")
        queue_commit[q] = cs.pop()
    smoke = {p: smoke_commits(repo, p) for p in PHASES}
    results = read_csv_columns(repo / "results" / "results.csv", RESULTS_ALLOWED)
    results_by_run = defaultdict(list)
    for r in results:
        results_by_run[r["run_id"]].append(r)
    if args.mutation_test:
        print(json.dumps(mutation_test(repo, runs, results_by_run), indent=1, sort_keys=True))
        return 0
    budget_rows = read_csv_all(repo / "results" / "budget.csv")
    with tempfile.TemporaryDirectory(prefix="eng-audit-", dir=args.tmp) as td:
        tmp = Path(td)
        c3 = check3(repo, runs, budget_rows, queue_commit, smoke, tmp)
    out = {
        "scope": {
            "runs": len(runs), "by_phase": dict(sorted(Counter(r.phase for r in runs).items())),
            "training_runs": dict(sorted(Counter(r.phase for r in runs if r.trains).items())),
            "rand_runs": dict(sorted(Counter(r.phase for r in runs if r.q["kind"] == "train" and r.arm == "rand").items())),
            "bench_rows": dict(sorted(Counter(r.phase for r in runs if r.q["kind"] == "bench").items())),
            "p4_scope": list(P4_SCOPE), "p4_done_since_pin": p4_more,
            "queue_commit": queue_commit, "smoke_commits": smoke,
            "results_rows_read": len(results), "results_runs": len(results_by_run),
        },
        "check1": check1(repo, runs, results_by_run),
        "check2": check2(runs, budget_rows, queue_commit),
        "check3": c3,
        "check4": check4(repo, runs, results_by_run, queue_commit, starts),
        "check5": check5(runs),
        "check6": check6(runs),
        "check7": check7(repo, runs, results_by_run),
    }
    text = json.dumps(out, indent=1, sort_keys=True, default=str)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
