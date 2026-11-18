# Digest 06 — engineering substrate (Phase 2)

Scope: `utils/log.py`, env fingerprint, `monitor/gpu_log.py`, `monitor/disk.py`, `runner/run.py`
preflight, `runner/queue.py`, sleep/suspend, test tiers, `tools/{runqueue,smoke,gc}.py`, §8.4.
HEAD `9d034d0`; tag `prereg-v1` → `8051120`. Read in full: 06 (798 lines), audit-05-06 §2–§6,
closure register §3.4 + §5, verify.py, hashing.py, pyproject, Makefile, test_env.py, .gitignore;
plus the 02 §7.2/§8, 05 §2.3/§3/§4.4/§5.5/§6.2, prereg §2 parts that bind lifecycle.
Notation: `06:544` = docs/architecture/06-engineering.md line 544; `A-56:510` = audit-05-06 line;
`CR` = closure-register. **G2** = needed for P1/G2; **LATER** = P2+/G3/analysis.

---

## 0. Machine facts (measured 2026-11-18 ≈ 22:45Z, read-only)

| Fact | Value | Command / evidence | Consequence |
|---|---|---|---|
| Init system | **runit** (PID 1 `runit`); `/run/systemd/system` absent | `cat /proc/1/comm`; `ls /run/systemd/system` | 06:603 systemd user unit and 06:614 `systemd-inhibit` do not exist here |
| Inhibit tools | `systemd-inhibit` not found; **`/usr/bin/elogind-inhibit`**, `/usr/bin/loginctl` | `which` | use `elogind-inhibit`; `--what` accepts `shutdown, sleep, idle, handle-power-key, handle-suspend-key, handle-hibernate-key, handle-lid-switch`; `--mode=block|delay` |
| elogind lid policy | `/etc/elogind/logind.conf` all defaults (commented): `HandleLidSwitch=suspend` (l.29), `HandleLidSwitchExternalPower=suspend` (l.30), `LidSwitchIgnoreInhibited=yes` (l.35), `IdleAction=ignore` (l.38); no `logind.conf.d` | grep | a `sleep` inhibitor does NOT stop lid-close suspend; only `handle-lid-switch` does (A-56:510–513) |
| Other suspend paths | `/usr/bin/zzz` (Void; writes `/sys/power/state` directly, bypasses logind inhibitors); UPower `CriticalPowerAction=Auto`, `PercentageAction=2.0` | which; UPower.conf l.67, l.114 | manual `zzz` cannot be inhibited; battery-critical irrelevant on AC |
| Sleep mode | `/sys/power/mem_sleep` = `[s2idle]` only | cat | suspend = s2idle; CUDA context loss on wake is the 06:617–619 path |
| runit services | `/etc/sv` 67 services; enabled (`/var/service`): agetty×6, alsa, auto-cpufreq, bluetoothd, cupsd, dbus, docker, **elogind**, libvirtd, lightdm, NetworkManager, nix-daemon, sshd, tailscaled, **thermald**, udevd. No user runsvdir (`~/service` absent) | ls | a runit service for the queue needs root (user action) |
| **NTP** | **none**: no ntp/chrony/openntpd in `/etc/sv` or `ps` | grep, ps | 06:625 "NTP assumed on" is false; the laptop clock was measured ≈ 328 s behind GitHub (gate-ledger:457; prereg:341) |
| WM / power mgr | bspwm, no DE power manager; `auto-cpufreq`, `thermald`, `upowerd` running | ps | nothing else suspends on idle |
| AC sysfs | `/sys/class/power_supply/AC` type=`Mains` online=`1`; `BAT0` status=`Full` cap 100; 3 `ucsi-source-psy-USBC000:00N` type=`USB` (one online=1) | cat | AC preflight reads `type==Mains && online==1` |
| Disk (repo fs) | `/dev/nvme0n1p3` ext4 on `/home`: size 615G, used 138G, **avail 450G** (483,062,603,776 B) | `df -h .` | constraints.md:16 "~95 GB free" is stale → 06:632–633 free-space thresholds will not fire before the 60 GB usage cap |
| Repo usage | `data/` 11,378 MiB (raw 5,687 / processed 3,068 / downloads 2,624 / manifests 1); `runs/` absent; `results/` 1 MiB; `.venv` 5,873 MiB | `du -s` | already above 06:638–639's "~7 GB data + ~2 GB spectrogram" |
| GPU / driver | `595.112.07, NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB`; open kernel module 595.112.07; power limit enforced 35.00 W (`power.limit` = `[N/A]`); `clocks.max.sm` 2100 MHz; compute mode Default | `nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv` | driver goes into fingerprint |
| **Driver/kernel updated after bench** | `xbps-query -p install-date nvidia` and `linux6.18` = **2026-11-12 20:01 CET**; kernel 6.18.63_1; `xbps-query --list-hold-pkgs` = empty | xbps | the 2026-11-08 bench (constraints.md:13) ran on an unrecorded older driver; no hold is set (D14) |
| nvidia-smi field names | driver accepts both `clocks_throttle_reasons.*` and `clocks_event_reasons.*`; CSV header canonicalises to `clocks_event_reasons.*` and `clocks.current.sm` | `--help-query-gpu` l.175–207; header output | pin event names (D18) |
| nvidia-smi timestamp | local time `2026/11/18 23:45:52.306`; with `TZ=UTC` → `2026/11/18 22:45:52.325` | ran both | sidecar must set `TZ=UTC` and convert to ISO-Z |
| Sample row (06 fields, `csv,noheader,nounits`) | `2026/11/18 23:45:52.381, 49, 0, 3.33, 210, 0x0000000000000001, Not Active, Not Active, 14` | ran | throttle fields are the strings `Active` / `Not Active` |
| Compute apps | `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader` → empty; plain `nvidia-smi` lists `/usr/libexec/Xorg` (type G, 4 MiB) | ran | GPU-idle check must use `--query-compute-apps` (D15) |
| `nvidia-smi -c` | is `--compute-mode` (a setter), **not** a sample count; there is no count flag | `nvidia-smi -h` | never pass `-c` in the sidecar |
| Python APIs | `time.CLOCK_BOOTTIME` present (BOOTTIME−MONOTONIC = −6e-7 s now: no suspend since boot); `os.pidfd_open` **absent** in this build; `os.waitid` present; boot_id readable | `uv run --frozen python -I` | suspend detection via BOOTTIME−MONOTONIC; PID liveness via `os.kill(pid,0)` + `/proc/<pid>/stat` starttime + boot_id |
| Host | 20 CPUs, 31 GB RAM | nproc, free | — |
| TensorBoard | **not in `uv.lock`** (`grep -ci tensorboard uv.lock` = 0); `import tensorboard` → `ModuleNotFoundError`; `import torch.utils.tensorboard` → `ModuleNotFoundError: No module named 'tensorboard'` | ran | see §1.1 and conflict K1 |
| Installed vs lock | numpy 2.3.5, scipy 1.17.1, threadpoolctl 3.8.0, pyyaml 6.0.3, torch 2.15.0+cu132, scikit-learn 1.9.1 (also torchaudio 2.11.1+cu132, torchvision 0.29.2+cu132, pandas 3.0.6, aeon 1.6.0, pytest 9.2.0, ruff 0.17.4, jepa-mu 0.1.0 editable): **all string-equal** to `uv.lock` | `importlib.metadata.version` vs `tomllib` | check 1 passes today; `nvidia-cudnn-cu13` 9.26.0.51 locked+installed |
| Manifest vs tag | `sha256sum prereg/MANIFEST-v1.sha256` = `dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa` = tag message; `sha256(prereg/preregistration.md)` = `b946e3a8…e0f7` = tag message; `merge-base --is-ancestor prereg-v1 HEAD` true | ran | check 2 passes today |
| verify --hash-only | `env -i HOME PATH OMP/OPENBLAS/MKL=1 uv run --frozen python -I -m jepa_mu.mu.verify --hash-only` → **exit 0, 0.175 s** | ran | cheap enough for every launch |

---

## 1. Module-by-module requirements

### 1.0 Hard constraints that shape every module (from the freeze)

- **Frozen code the substrate may import but never edit** (`frozen_paths()` output, 21 paths =
  MANIFEST lines): `src/jepa_mu/__init__.py`, `utils/__init__.py`, **`utils/hashing.py`**,
  `utils/numeric.py`, `models/__init__.py`, `models/recipes.py`, `data/__init__.py`,
  `data/masks.py`, `data/tokenizers.py`, all `mu/*.py`, `configs/mu/pipeline.yaml`,
  `configs/backbones/b{1,2,3}.yaml`. So new helpers (sha256-12, atomic writes) go in **new**
  files, never in `hashing.py`. New files in `utils/` are outside the closure as long as no
  frozen file imports them (impossible by construction).
- **`uv.lock` is certified** (MANIFEST line 124, `verify.py:104` `CERTIFIED_FILES`). Any new
  dependency changes the lock → `verify --hash-only` prints `MISMATCH uv.lock` → every preflight
  fails until an amendment (`MANIFEST-v1.{n}` + tag `prereg-v1.{n}`, user approval A07;
  prereg:364–366). **Phase-2 substrate = stdlib + already-locked packages only.** pyproject.toml
  is *not* certified (pytest markers may be added; never deps).
- Never import `jepa_mu.mu.predict` (pins OMP/OPENBLAS/MKL=1 process-wide, `predict.py:110–112`;
  06:216–218). Verified: importing `jepa_mu.mu.verify`, `utils.hashing`, `models.recipes` loads
  neither predict nor numpy. The runner calls verify **only as a subprocess**.
- `-I` implies `-E`, so `PYTHONHASHSEED` is ignored in every `python -I` child: str-hash order
  differs per process. Training/log code must never depend on set/str-hash iteration order; the
  resume test must kill and resume across **two processes** to catch it.

### 1.1 `utils/log.py` — CSV/JSONL truth (06 §4) — **G2**

Responsibility: the only writer primitives for `train_log.csv`, `events.jsonl`,
`mediators.jsonl`, `gpu_log.csv`, `status.json`, `meta.json`.

Pinned: "Written with line-buffered appends and flushed every write, so a crash loses at most one
line" (06:365–367); "TensorBoard is strictly a human monitor … never parsed by analysis code"
(06:368–371); all timestamps UTC (06:625); run dir layout 06:350–363 (`config.yaml, meta.json,
status.json, train_log.csv, events.jsonl, mediators.jsonl, gpu_log.csv, tb/, ckpt/{last,prev,best}.pt,
features/`); `train_log.csv` = "one row per epoch: loss(es), lr, val metric, img/s, epoch
wall-clock" (06:355); `events.jsonl` = "resume, OOM, nan, throttle alert, checkpoint,
stop(reason)" (06:356) + each determinism warning "captured once" (06:483–484); `meta.json` =
"code_commit, config_hash, env_fingerprint, gpu, driver, start/end UTC" (06:353).

PROPOSED API:
```python
def utc_now() -> str                     # "2026-11-18T22:45:52.123Z" (ms, Z); one format everywhere
def atomic_write_json(path: Path, obj: Mapping) -> None   # canonical_json → tmp in same dir →
                                         # fsync(file) → os.replace → fsync(dir)  (02:610–612)
def repair_tail(path: Path) -> int       # truncate bytes after the last b"\n"; returns bytes cut (D06)
class CsvLog:
    def __init__(self, path: Path, columns: Sequence[str]) -> None  # repair_tail; write header if
        # empty; else header must equal columns exactly (raise otherwise)
    def append(self, row: Mapping[str, object]) -> None  # keys == columns; floats via repr();
        # NaN → "" (nullable); one os.write of one line; flush; os.fsync
    def rewind(self, keep: Callable[[dict[str, str]], bool]) -> int  # rewrite keeping rows,
        # atomically (tmp+replace); used on resume: keep epoch <= ckpt epoch (D21)
class JsonlLog:                          # same contract; line = canonical_json(obj) (hashing.py:53)
    def append(self, obj: Mapping) -> None
    def rewind(self, keep: Callable[[dict], bool]) -> int   # mediators: keep step <= ckpt cursor
def event(run_dir: Path, kind: str, source: str, **fields) -> None  # O_APPEND, one write(<4 KiB)
```
- `canonical_json` raises on NaN/inf (hashing.py:57–58): callers map non-finite to `None` plus a
  `nonfinite` field (needed for `nan` events). Floats print `%.12g` (hashing.py:41): adequate
  for logs, deterministic for the resume test.
- Multiple writers of `events.jsonl` (trainer, sidecar, queue): each opens `O_APPEND` and writes
  one whole line per `os.write` (< 4 KiB) on ext4. `events.jsonl` is never rewound (audit trail);
  `train_log.csv` and `mediators.jsonl` are rewound to the checkpoint on resume (02:654–655
  "a replayed snapshot overwrites its own key" implemented as truncate-then-append, CR D21).
- Event `kind` enum (PROPOSED, closed): `attempt_start, attempt_end, resume, checkpoint, oom,
  nonfinite, stop, determinism_warning, throttle_alert, throughput_alert, cooldown_requested,
  cooldown, ac_lost, ac_restored, disk_warn, disk_halt, hang_kill, suspend_detected,
  preflight_fail, gc`.
- `train_log.csv` columns: owned by the trainer digest (02 §1.7). Substrate requirement: timing
  columns (`img_per_s`, `epoch_wall_s`, `ts_utc`) are named so the resume test can drop them (D13).
- **TensorBoard: not installed and not in `uv.lock`** (§0). Adding it breaks the frozen lock (K1).
  RECOMMENDED: no TB writer, no `tb/` dir in Phase 2; the human window is a read-only
  `tools/status.py`-style table over `status.json` + `train_log.csv` tails (PROPOSED, optional).
  Option B (keeps TB, no lock change): a converter run outside the project venv
  (`uvx --from tensorboard …`) that reads CSV and writes `tb/`. Either way analysis never reads TB.

### 1.2 Environment fingerprint (06 §1.3, §7.3 check 1) — **G2**

Pinned: "`env_fingerprint` … = sha256-12 over the concatenation of: `torch.__version__`,
`torch.version.cuda`, cuDNN version, GPU name, NVIDIA driver version, and the hash of `uv.lock`.
The runner computes it at launch and writes it to `runs/{run_id}/meta.json`. **Rule: rows with
different fingerprints are never silently pooled**" (06:140–146). Check 1 "records the versions in
each run's fingerprint" (06:557). 04:131: CPU probe "thread count fixed at G3 and recorded in the
env fingerprint". 05 col 29: `sha256-12`, "torch+cuda+driver+lock hash".

PROPOSED (`src/jepa_mu/runner/env.py`, new file):
```python
LOCK_CHECKED = ("numpy", "scipy", "threadpoolctl", "pyyaml", "torch", "scikit-learn")  # 06:555–556
def lock_versions(lock: Path) -> dict[str, str]          # tomllib; {p["name"]: p["version"]}
def check_installed(lock: Path, names=LOCK_CHECKED) -> list[str]
    # importlib.metadata.version(n) == lock_versions[n] by string equality (verified: torch
    # "2.15.0+cu132" both sides); line per miss: "PKG-MISMATCH numpy installed=X lock=Y"
def nvidia_query(fields: Sequence[str]) -> dict[str, str]
    # subprocess ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
    # env TZ=UTC; NVML only, never a CUDA context
def fingerprint_fields(repo_root: Path) -> dict
    # {"torch": torch.__version__, "cuda": torch.version.cuda,
    #  "cudnn": torch.backends.cudnn.version(), "gpu_name": nvidia_query name,
    #  "driver": nvidia_query driver_version, "uv_lock_sha256": sha256_file(uv.lock),
    #  "packages": {n: version for n in LOCK_CHECKED}, "python": platform.python_version(),
    #  "cpu_probe_threads": <G3 value; null before G3>}
def env_fingerprint(fields: Mapping) -> str   # sha256(canonical_json(fields).encode()).hexdigest()[:12]
```
- "Concatenation" has no separator in 06:140; canonical_json of a dict is the unambiguous form
  (PROPOSED). sha256-12 = first 12 hex chars (same convention as `config_hash`, 05 col 27).
- GPU name/driver from nvidia-smi (no CUDA context). cuDNN via `torch.backends.cudnn.version()`
  inside `run.py` after the GPU-idle check (what torch actually loaded); the locked wheel is
  `nvidia-cudnn-cu13 9.26.0.51`.
- Today's values: torch `2.15.0+cu132`, cuda `13.2` (tests/test_env.py:7–8), driver
  `595.112.07`, GPU `NVIDIA GeForce RTX 3050 Laptop GPU`, uv.lock sha256 `34a20693…33ee`.
- Baseline: no fingerprint or driver version was recorded at G1 (grep of ledger/prereg: none).
  PROPOSED `results/env_baseline.json` = {fields, fingerprint, recorded_utc, ledger_entry},
  written once before the first P1 GPU run and ledgered; re-confirmed at G3 (D16, D14).
- Kernel, hostname and boot_id go in `meta.json` as context, **outside** the hash (PROPOSED).

### 1.3 `monitor/gpu_log.py` — nvidia-smi sidecar (06 §5.2–§5.3)

Pinned (06:403–414): child process "for the duration of each run"; query
`timestamp,temperature.gpu,utilization.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active,
clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,memory.used`,
`--format=csv,noheader -l 10 >> runs/{run_id}/gpu_log.csv`; "10-second cadence ≈ 8,640 rows/day
≈ 1 MB/day"; also appends to `results/gpu_log_all.csv` "with a `run_id` column". No `-pl`
power capping (06:435–437).

Exact field list (D18 RECOMMENDED: event names, which the header prints; same order as 06):
```python
GPU_FIELDS = ("timestamp", "temperature.gpu", "utilization.gpu", "power.draw", "clocks.sm",
              "clocks_event_reasons.active", "clocks_event_reasons.sw_thermal_slowdown",
              "clocks_event_reasons.hw_thermal_slowdown", "memory.used")
CMD = ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits", "-l", "10"]
# env: {"TZ": "UTC", "PATH": ...}; NEVER "-c" (it is --compute-mode)
```
PROPOSED sidecar (python loop over the `-l 10` stdout):
```python
def parse_sample(line: str) -> dict            # "2026/11/18 22:45:52.325" → "2026-11-18T22:45:52.325Z";
    # "Active"→1, "Not Active"→0; "[N/A]"/"N/A" → "" ; ints/floats as printed (nounits)
def run_sidecar(run_dir: Path, run_id: str, all_log: Path, interval_s: int = 10) -> int
    # header (own, written once): timestamp_utc,temperature_gpu,utilization_gpu,power_draw_w,
    #   clocks_sm_mhz,event_reasons_active,sw_thermal_slowdown,hw_thermal_slowdown,memory_used_mib,ac_online
    # gpu_log_all.csv = run_id + same columns; each line CsvLog.append (flush; fsync optional)
    # exits when os.getppid() != the ppid at start (orphan guard; pidfd absent) or on SIGTERM
    # AC: reads power_supply each sample; on 1→0 / 0→1 emits event ac_lost / ac_restored (06:622–624)
def summarize(gpu_log: Path, baseline: Path | None) -> dict
    # {"n_samples", "throttle_pct", "median_sm_clock_mhz", "clock_derate", "hw_thermal_max_run_s"}
```
Derived metrics, pinned (06:418–441):
- `throttle_pct` = "share of samples where `sw_thermal_slowdown` or `hw_thermal_slowdown` is
  active", 0–100, → results col 21. `median_sm_clock_mhz` (int) → col 22.
- Clock derate = "median SM clock during the run ÷ cold-GPU SM clock from the P1 thermal re-bench
  baseline (stored in `results/thermal_baseline.json`)".
- Throughput guard: "rolling img/s … below 60% of the pilot-measured rate for that cell shape for
  > 30 min" → `events.jsonl` alert. A10 (05:911–915): 60% is "a logged alert only"; "A run whose
  mean throughput is < 75% of the pilot rate stops the queue at the next run boundary".
- Cooldown: "`hw_thermal_slowdown` … active > 10 consecutive minutes → the queue inserts a
  15-minute idle gap **between** runs. Never mid-run" (06:427–434).
- Cadence: "Computed at run end (and every 10 min while running)" (06:418).
- Weekly thermal summary: "median/p95 temperature, total throttle minutes, derate trend →
  `results/gate-ledger.md`" (06:438–441) — a manual/agent weekly task (05:1118–1120, CR D19).

PROPOSED pins where 06 is silent:
- Sample filter for `throttle_pct` and `median_sm_clock_mhz`: samples with
  `utilization_gpu ≥ 50` (idle samples sit at ~210 MHz with the gpu_idle bit, verified, and
  would drag both). NaN/empty if none. Low consequence: context columns, Flag 7 (06:716–720).
- "> 10 consecutive minutes" = a run of consecutive samples with `hw_thermal_slowdown=1` whose
  timestamps span ≥ 600 s → event `cooldown_requested` once per run.
- Cold-GPU SM clock = median `clocks_sm_mhz` over minutes 0–5 of the 1 h re-bench (same window
  as A14's D numerator/denominator, CR:778–788). `thermal_baseline.json` =
  {cold_sm_clock_mhz, D, window_utc, driver, bench_commit}.
- Throughput guard reads per-epoch `img_per_s` from `train_log.csv`: alert iff every epoch
  finished in the last 30 min is < 0.6 × pilot rate and the span is ≥ 30 min.

G2: sidecar + `summarize` (`throttle_pct`, median clock) + cooldown + AC events + the re-bench's
`thermal_baseline.json`. LATER: throughput guard and 75% stop (need pilot rates), weekly summary.

### 1.4 `monitor/disk.py` — watchdog + GC (06 §8.3)

Pinned: "checks free space every 10 min: **< 20 GB → warn** (event + ledger); **< 10 GB → stop
launching new runs** (current run finishes)" (06:632–633). Budget "datasets ≤ 30 GB, everything ≤
60 GB" (06:630; constraints.md:16). GC (06:634–638): "`features/` caches deleted only after their
probe rows are verified present in `results.csv` (the state machine's `gc` transition); finished
runs keep `last.pt` + `best.pt` only (`prev.pt` pruned); pilot checkpoints pruned after gate 3; TB
… scalars only". 02:616–617: "after completion, `prev.pt` is pruned".

PROPOSED API:
```python
FREE_WARN_B, FREE_HALT_B = 20 * 10**9, 10 * 10**9      # 06:632–633 ("GB" read as 10^9)
USAGE_WARN_B, USAGE_HALT_B = 50 * 10**9, 58 * 10**9     # PROPOSED, against the 60 GB cap (D12)
USAGE_DIRS = ("data", "runs", "results")                 # A-56:531
@dataclass(frozen=True)
class DiskState: level: Literal["ok", "warn", "halt"]; free_b: int; usage_b: int; detail: str
def free_bytes(path: Path) -> int                        # os.statvfs: f_bavail * f_frsize
def usage_bytes(repo_root: Path, dirs=USAGE_DIRS) -> int # os.scandir walk, st_blocks*512, no symlink follow
def check(repo_root: Path) -> DiskState                  # halt if free<HALT or usage>USAGE_HALT; warn similarly
def gc_plan(run_dir: Path, results_csv: Path, phase_state: ...) -> list[Path]   # pure; testable
def gc_apply(plan: list[Path], run_dir: Path) -> None    # deletes; event("gc", paths=...)
```
- Today the free-space rule is inert (450 GB free); the usage cap is the binding one (data/ is
  already 11.4 GB). The watchdog runs in the queue's main loop every 600 s and once in preflight.
- GC never deletes `runs/*.failed.{n}` logs (evidence, 05:134–136); it may delete their `*.pt`
  (PROPOSED). GC never runs on a run whose rows are not verified in `results.csv`.
- G2: `check` (preflight + watchdog) and `prev.pt` prune at `done`. LATER: `features/` GC
  (no endpoint rows in P1: 05:126 tuning runs and P1 timing runs feed G3, not results rows),
  pilot-checkpoint prune after G3, D12 retention rules.

### 1.5 `runner/run.py` preflight (06 §7.3 in full + Phase-2 checks 1–2) — **G2**

Pinned (06:544–551): "Refuses to start a run unless: git tree clean …; tag `prereg-v1` reachable;
the frozen config layer (`configs/runs/*.yaml`, every field except `lr` and `compute_cap_gpu_s`)
matches the G3 manifest, and each derived file (`configs/derived/{run_id}.json` …) matches its
ledger record; disk ≥ the halt threshold (§8); on AC power; the gate-1 hash check
(`jepa_mu.mu.verify`) passes; GPU idle (no other process in `nvidia-smi`); env fingerprint matches
the one recorded at gate 3. Each check failure is one clear line and a nonzero exit — the queue
skips nothing silently." Check 1 (06:553–558), check 2 (06:560–564). Env-i verify (06:218–220,
prereg:280–290 verbatim). 02:546–548: the gate-1 hash check "runs at every process start".

PROPOSED: preflight logic in `src/jepa_mu/runner/preflight.py` (run.py calls it; 06 owns the
split). `def preflight(run_id: str, repo_root: Path, ctx: PreflightContext) -> list[str]` returns
failure lines; run.py prints each as `PREFLIGHT-FAIL <id> <detail>` and exits **3**. All checks
run (no short-circuit), cheapest first:

| id | Check | Exact implementation | Today |
|---|---|---|---|
| PF01 | clean tree, scoped (D23) | `git status --porcelain --untracked-files=all -- src tools tests configs/base.yaml configs/datasets configs/backbones configs/arms configs/mu pyproject.toml uv.lock .python-version Makefile prereg` → empty | clean |
| PF02 | code commit (05:362–366, 06:538–540) | `git rev-parse HEAD` == queue start commit **and** == the phase's smoke-pass commit (`results/smoke/{phase}.json`), unless the run config carries an amendment number (A08). `code_commit` = `git rev-parse --short=12 HEAD` | — |
| PF03 | tag reachable | `git cat-file -t prereg-v1` == `tag`; `git merge-base --is-ancestor prereg-v1 HEAD` exit 0; `git rev-parse prereg-v1^{commit}` == `8051120b2a9126be18909a6e428120b18c9b2bf3` | pass |
| PF04 | manifest vs tag (check 2) | T = newest of `git tag --list prereg-v1 'prereg-v1.*' --merged HEAD --sort=-v:refname`; parse `sha256\((MANIFEST-v1(?:\.\d+)*)\)=([0-9a-f]{64})` from `git cat-file -p T`; `sha256_file(prereg/<name>.sha256)` must equal | pass (`dcbe8ea4…`) |
| PF04b | prereg vs tag (PROPOSED; prereg.md is not in the manifest) | parse `sha256\(prereg/preregistration\.md\)=([0-9a-f]{64})`; compare | pass (`b946e3a8…`) |
| PF05 | gate-1 hash check | `subprocess.run(["env","-i",f"HOME={home}",f"PATH={path}","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","uv","run","--frozen","python","-I","-m","jepa_mu.mu.verify","--hash-only", *(["--manifest", m] if amended else [])], cwd=repo_root, capture_output=True)`; rc 0 pass; rc 1 → forward each stdout line (`MISMATCH`/`MISSING`/`UNLISTED`); any other rc (2 = argparse, traceback) → fail with stderr tail | rc 0, 0.175 s |
| PF06 | installed == lock (check 1) | `check_installed(uv.lock)` (§1.2); PROPOSED also `sys.prefix == repo_root/".venv"` | pass |
| PF07 | config layers | frozen: sha256 `configs/runs/{run_id}.yaml` vs G3 manifest (P1: PROPOSED `configs/runs/MANIFEST-p1.sha256`, committed at P1 start); derived: sha256 `configs/derived/{run_id}.json` vs a machine record (PROPOSED `results/derived.csv`: run_id, path, sha256, written_utc) | n/a yet |
| PF08 | disk | `disk.check(repo_root).level != "halt"` | ok |
| PF09 | AC power | any `/sys/class/power_supply/*` with `type=="Mains"` and `online=="1"`; no Mains supply → fail (closed) | AC online=1 |
| PF10 | GPU idle (D15) | `nvidia-smi --query-compute-apps=pid --format=csv,noheader` rc 0 and stdout empty | empty |
| PF11 | fingerprint | `env_fingerprint(fingerprint_fields()) == results/env_baseline.json["fingerprint"]` (cuDNN read in-process; PF10 first) | no baseline yet |

- Every invocation of the training child and of verify goes through `uv run --frozen`
  (06:557–558; prereg:293–296). PROPOSED child command:
  `uv run --frozen python -I -m jepa_mu.runner.run <run_id>` with cwd=repo_root,
  `start_new_session=True`, env = minimal (HOME, PATH, TZ=UTC, `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  per 06:481–482; run.py also hard-sets it before importing torch and asserts it).
- After preflight: record `meta.json` (code_commit, config_hash, env_fingerprint + fields, gpu,
  driver, tag name, manifest sha, boot_id, kernel, start UTC), copy config (05:198–202).
- Resume identity (02:640–641): refuse resume if config hash or gate-1 manifest hash differs →
  exit **4** (blocked, human).
- PROPOSED exit-code contract run.py → queue: `0` finished (rows staged/written; includes
  `stopped_by=diverged`, which is a normal stop, CR A32 / 02:574–578, never retried); `3`
  preflight refused → `blocked`; `4` identity refusal → `blocked`; `5` CUDA OOM →
  `interrupted` cause=oom (P1 needs the cause, A12); any other rc or signal → `interrupted`
  cause=crash.
- G2: PF01–PF06, PF08–PF11, PF07 against the P1 manifest. LATER: PF07 derived layer (P2+),
  G3 manifest, amendment-number path of PF02, PF04 amendment parsing exercised at the first
  `prereg-v1.0.1`/`prereg-v1.1` tag.

### 1.6 `runner/queue.py` — lifecycle, supervision, heartbeats, auto-resume (06 §8.1) — **G2**

Pinned: state diagram 06:584–595 (`queued → preflight → running | blocked`; `blocked → preflight`
"human fixes cause"; `running → running` checkpoint "≥10 min, epoch boundary"; `running →
interrupted` "crash / suspend / OOM"; `interrupted → running` "auto-resume from last.pt (≤3
attempts)"; `interrupted → failed` "4th failure — human required"; `running → evaluating`
"stopping rule fired"; `evaluating → done` "results.csv rows written"; `done → gc` "features/
evicted after rows verified"). Queue: "consumes `queue.csv` (frozen order from gate 3) strictly in
order, one run at a time … It is itself crash-tolerant: all state lives in `status.json` files"
(06:598–602). Heartbeat: "the training process touches `status.json` every 60 s. The queue runner
treats a heartbeat older than 5 min with a live PID as a hang (kill, count as attempt, resume)
and a dead PID as a crash (resume). Three automatic resume attempts per run; the fourth failure
marks `failed` and stops the queue *for that cell only*" (06:605–609). Failed runs block "only
its dependents (its cell's cap_S and S configs), never other cells" (05:882–884). 02:661–663:
supervisor restarts "with exponential backoff (30 s → 10 min)". 05:915–916: < 75% throughput
"stops the queue at the next run boundary". Re-execution keeps run_id; old dir renamed
`runs/{run_id}.failed.{n}` (05:133–136).

PROPOSED `status.json` (atomic_write_json; enum fixes C7):
```python
STATES = ("queued", "preflight", "blocked", "running", "interrupted", "evaluating", "done", "gc", "failed")
{"run_id", "state", "attempts",          # consecutive counted interruptions since last ckpt progress
 "attempts_total", "pid",                 # the python child's os.getpid(), written by the child
 "pid_starttime",                         # /proc/<pid>/stat field 22 (PID-reuse guard; no pidfd)
 "pgid", "boot_id",                       # /proc/sys/kernel/random/boot_id
 "susp_offset_start",                     # CLOCK_BOOTTIME − CLOCK_MONOTONIC at child start
 "last_beat_utc", "last_beat_mono",       # CLOCK_MONOTONIC (excludes suspend): hang test uses this
 "ckpt_step", "cause", "blocked_reason", "history": [...]}
```
- **Single-writer handoff** (resolves 06:354 vs 06:605 two writers): the queue writes
  `status.json` only while no child is alive; the child is the sole writer while alive (beat
  fields). The queue reads only.
- Heartbeat: child calls `beat()` from the main thread at every train step, validation batch,
  extraction batch and probe epoch; rate-limited to one write per 60 s. A beat thread would keep
  beating through a hung CUDA call, so threads are forbidden for beats.
- Hang: same boot_id, PID alive, and `mono_now − last_beat_mono > 300 s` → `os.killpg(pgid,
  SIGTERM)`, 30 s grace, `SIGKILL` → cause=hang (counted). Kill the **group**: `uv run` is the
  Popen child and python is its child.
- Dead: `os.kill(pid, 0)` raises, `pid_starttime` differs, or boot_id changed → cause=crash or
  reboot (counted unless suspend-classified).
- Suspend classification (D07): `susp_offset_now − susp_offset_start > 5 s` (PROPOSED) during
  the child's life → cause=suspend, event `suspend_detected`, **not** counted.
- Attempt rule (D20): auto-resume while `attempts ≤ 3`; the 4th counted consecutive
  interruption without checkpoint progress → `failed`. `attempts` resets when `ckpt_step`
  advanced. Backoff before relaunch k: `min(30 * 2**(k-1), 600)` s. P1 timing/shape rows: A12
  (CR:750–762) "a crash that recurs on one re-run makes the slot infeasible" → queue row
  `max_resumes=1` (PROPOSED column).
- No `last.pt` yet → relaunch from step 0 under the same seed (equivalent to resuming the
  deterministic init; never a new seed, 02:572–573). Lost GPU time → budget `reserve:lost`.
- Order: next = first row in frozen order whose state ∈ {queued, interrupted-resumable} and whose
  `depends_on` are all `done` (D11; CR:1491). Never reorder (06:654–655). One instance:
  `fcntl.flock(runs/.queue.lock, LOCK_EX | LOCK_NB)`.
- Blocked: integrity failures (PF01–PF07, PF11, exit 4) halt the queue (exit nonzero, line
  printed). Transient failures (PF08 disk, PF09 AC, PF10 GPU busy) → `blocked`, re-preflight every
  300 s (PROPOSED: 06:648–651 "the GPU should never be idle while the queue is non-empty").
- Between runs: honour `cooldown_requested` (sleep 900 s, event `cooldown`), disk halt (launch
  nothing), A10 throughput stop (LATER). The queue refuses to start if HEAD ≠ the commit it
  recorded at start (code reloaded mid-queue).
- `evaluating → done` needs staged rows (`runs/{id}/rows.csv`) appended idempotently (D06);
  `done → gc` needs rows verified in `results.csv`.
- Startup reconciliation (D10), PROPOSED one action per row:

| status.state | PID / boot | ckpt | rows | Action |
|---|---|---|---|---|
| running/evaluating | alive, same boot, beat ≤ 300 s | any | — | adopt and monitor (no relaunch) |
| running/evaluating | alive, beat > 300 s | any | — | hang path |
| running/evaluating | dead or boot changed | any | — | `interrupted`; resume from newest valid ckpt |
| interrupted | — | any | — | attempt rule |
| queued/preflight/blocked | — | — | — | preflight |
| done | — | — | staged rows not all in results.csv | re-append idempotently |
| done | — | — | all present | gc-eligible |
| (no status.json) but `runs/{id}/` exists | — | — | — | `blocked` "orphan run dir" (human) |

- `ckpt/.tmp.pt` is never deleted before a successful load (02:617–619 "deletes nothing").
- G2: everything above except `depends_on` content, A09 dependents, A10 stop. P1 queue file:
  location unpinned (06:598, K14) → PROPOSED `configs/queues/p1.csv` (`order, run_id, kind
  {train,bench}, depends_on, max_resumes, budget_category`), committed and ledgered.

### 1.7 Sleep / suspend / power (06 §8.2) — **G2**

Pinned: "While the queue is non-empty, the runner wraps itself in `systemd-inhibit
--what=sleep:idle --why="jepa-mu grid"` … Lid-close behavior is left to the user" (06:613–616).
Suspend → "CUDA context is dead on wake; the trainer's next CUDA call raises, the process exits
nonzero, the heartbeat path resumes from `last.pt`. Cost: ≤ one short epoch" (06:617–621). AC
preflight; "the monitor also fires an event if AC drops mid-run (the run continues …)"
(06:622–624). "all timestamps UTC; NTP assumed on" (06:625–626). Optional systemd user unit with
`Restart=on-failure` (06:602–604).

This machine (§0): no systemd. RECOMMENDED (`tools/runqueue.py`): if `JEPA_MU_INHIBIT` is unset,
re-exec itself as
`elogind-inhibit --what=sleep:idle:handle-lid-switch --who=jepa-mu --why="jepa-mu grid" --mode=block <argv>`
(fall back to `systemd-inhibit` with the same flags if present; neither present → refuse to
start). `:handle-lid-switch` only if the user picks it (D08). The inhibitor lives as long as the
queue process, and the queue exits when no runnable row remains ("while non-empty").
- A suspend after wake may hang a CUDA call instead of raising; the 300 s hang path covers it.
- Unverified: whether polkit lets an unprivileged active session take `handle-lid-switch` (not
  tried: it would create a lock). First P1 action: run the re-exec once and check
  `elogind-inhibit --list`.
- Not inhibitable: `zzz`/`ZZZ` (writes `/sys/power/state` directly). Document: do not use them
  during the window.
- Service: no user runsvdir exists; a runit service needs root, and the user's global rule is
  "no background services unless asked". RECOMMENDED for G2: start the queue by hand (terminal or
  tmux); `status.json` makes a restart exact. A runit service stays optional and is the user's call.
- NTP: absent; ledger measured ≈ 328 s skew. Heartbeats and hang tests use CLOCK_MONOTONIC, so
  NTP stepping is harmless to supervision, but UTC timestamps in the prereg trail are skewed.
  User decision (enable chronyd, or record the offset at each gate).

### 1.8 `runner/budget.py` and §8.4 prioritization

Pinned (06:643–661): lever 1 "the GPU should never be idle while the queue is non-empty … verify
via `results/gpu_log_all.csv` utilization gaps in the weekly review"; lever 2 "the pre-registered
degradation ladder (05 §5.6), in its frozen order, each activation filed as a prereg amendment";
"**Never:** reordering the queue to chase promising-looking cells …, trimming seeds, or relaxing
stopping rules"; item 4 (Q8): projection > 240 h after ladder → "the grid **finishes if the
projection is ≤ 300 h**", breach disclosed; "Above 300 h the grid stops and the user rules";
"The budget ledger (`runner/budget.py`, updated per run) … planned vs measured vs projected, per
phase, in the gate ledger every week". 05:901–902: "projected total = spent + Σ(remaining planned
× measured-rate/planned-rate)". G2 escalation: after **10 GPU-h** of reserve on the smoke test, the
user chooses {fallback; proceed with G2 recorded as failed} (05:468–471).

PROPOSED (`results/budget.csv`, append-only via CsvLog; D22):
`run_id, attempt, category, wall_s, cuda_gpu_s, start_utc, end_utc, outcome`, with
`category ∈ matrix:row{N} | tuning | continuation | reserve:{g2-debug, alt-timing, smoke, reexec,
lost}` (A-56:464), `wall_s` = CLOCK_MONOTONIC lifetime of the attempt (suspend excluded, includes
lost work) and `cuda_gpu_s` = the trainer's accumulator (02:335–337; cap only).
```python
def charge(run_id: str, attempt: int, category: str, wall_s: float, cuda_gpu_s: float, outcome: str) -> None
def spent_h(category_prefix: str = "") -> float      # Σ wall_s / 3600
def g2_escalation_due() -> bool                       # spent_h("reserve:g2-debug") >= 10.0
def project(plan: Mapping, measured: Mapping) -> dict # LATER: 05 §5.5 item 4 / G3 digest
```
G2: `charge`, `spent_h`, `g2_escalation_due`. LATER: projections, ladder, weekly report.

### 1.9 Thin tools (06:222–224: "parse argv and call into the package")

| Tool | Calls | Flags (PROPOSED) | When |
|---|---|---|---|
| `tools/runqueue.py` | inhibit re-exec (§1.7) → `runner.queue.main(queue_csv)` | `--queue PATH` | G2 |
| `tools/smoke.py` | `runner.smoke.run_phase(phase)` | `--phase p1…p6` | G2 (P1 smoke) |
| `tools/gc.py` | `monitor.disk.gc_plan` / `gc_apply` | `--dry-run` default, `--apply` | G2 minimal (prev.pt); full LATER |

Tool flags are operational, not config knobs (05:203–205 forbids config overrides only).

---

## 2. Tests the spec implies

Tier rules (06 §7): unit = `pytest`, "run on every change; seconds" (06:515); smoke = GPU
"~15 min; before every phase and after any change to `train/`, `eval/`, `models/`" (06:533);
"A phase may not start until its smoke test passed on the exact commit that will run it —
recorded in the gate ledger with the commit hash" (06:538–540); "`make check` = ruff + pytest
locally" (06:567–568; Makefile:4). PROPOSED: pytest marker `gpu` added beside `network`
(pyproject.toml:50–53; addopts `-m 'not network and not gpu'`), so `make check` stays CPU-only.

### 2.1 Unit (CPU, `make check`)

| Test (PROPOSED name) | Assertion / values |
|---|---|
| `test_runner_never_imports_predict` | subprocess `python -I -c` importing every Phase-2 module (`runner.*, monitor.*, utils.log, train.*, eval.*`): `'jepa_mu.mu.predict' not in sys.modules` and `OMP_NUM_THREADS` unset (06:216–218; pattern tests/models/test_models.py:126–133) |
| `test_no_static_import_of_predict` | AST scan of `src/jepa_mu/**` outside `mu/`: no `import jepa_mu.mu.predict` / `from jepa_mu.mu import predict` |
| `test_csvlog_flush_and_header` | append → bytes on disk before close; reopen with other columns raises |
| `test_repair_tail` | file ending `b"a,b\n1,2\n3,"` → repaired to `b"a,b\n1,2\n"`, returns 2 |
| `test_rewind_keeps_prefix` | rows epoch 1..5, `rewind(epoch<=3)` → rows 1..3; atomic (tmp gone) |
| `test_atomic_write_json` | content == canonical_json; no `.tmp` left; reader never sees a partial file |
| `test_events_nonfinite` | NaN field becomes null + `nonfinite` key; canonical_json never raises |
| `test_lock_versions_and_check_installed` | real `uv.lock` → numpy `2.3.5`, torch `2.15.0+cu132`; `check_installed` = [] in this venv; a fake lock with numpy `2.5.4` → one `PKG-MISMATCH numpy installed=2.3.5 lock=2.5.4` line |
| `test_fingerprint_stable_and_sensitive` | same fields → same 12-hex; any field change (driver `595.112.07`→`595.112.08`) → different; key order irrelevant |
| `test_manifest_vs_tag` | temp git repo, annotated tag message `…; sha256(MANIFEST-v1)=<h>`: match passes; edit manifest → fail; tags `prereg-v1`, `prereg-v1.0.1` → `prereg-v1.0.1` chosen; tag not merged into HEAD → fail; real repo → pass (`dcbe8ea4…`) |
| `test_verify_argv_and_env` | built argv == `["env","-i","HOME=…","PATH=…","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","uv","run","--frozen","python","-I","-m","jepa_mu.mu.verify","--hash-only"]`, cwd = repo root; rc 1 lines forwarded; rc 2 → fail |
| `test_verify_hash_only_real` | real subprocess at HEAD → rc 0 (0.18 s measured) |
| `test_clean_tree_scope` | temp repo: dirty `results/x.csv` and `configs/runs/a.yaml` → pass; dirty or untracked `src/x.py` → one PF01 line |
| `test_ac_power` | fake sysfs root: Mains online=1 → pass; 0 → fail; no Mains → fail |
| `test_gpu_idle_parse` | injected nvidia-smi stdout `""` → pass; `"1234\n"` → fail; rc≠0 → fail |
| `test_preflight_reports_all` | 3 injected failures → 3 lines, exit 3 |
| `test_parse_sample` | `"2026/11/18 22:45:52.325, 49, 0, 3.33, 210, 0x0000000000000001, Not Active, Not Active, 14"` → ts `2026-11-18T22:45:52.325Z`, sw=0, hw=0, clock 210 |
| `test_throttle_pct_and_median` | 10 samples (util ≥ 50), 3 with sw or hw active → 30.0; idle samples excluded |
| `test_cooldown_rule` | hw active over 59 samples spanning 590 s → no request; span ≥ 600 s → one request |
| `test_sidecar_orphan_exit` | parent killed → sidecar exits ≤ 1 interval |
| `test_disk_levels` | injected free/usage: free 9e9 → halt; 15e9 → warn; usage 58.1e9 → halt |
| `test_gc_plan` | finished run: plan = {prev.pt, features/ iff rows verified}; never `.failed.*` logs; never unverified features |
| `test_queue_lifecycle_fake_child` | fake run cmd (python script with exit codes 0/3/4/5/crash): 0 → done; 3 → blocked + queue stops; 5 → interrupted cause=oom |
| `test_queue_hang_kill` | child stops beating (heartbeat timeout injected 2 s): group killed, cause=hang, attempts=1 |
| `test_attempts_reset_on_progress` | 3 crashes with `ckpt_step` advancing each time → never failed; 4 crashes without progress → failed; suspend-classified exit (injected offset +60 s) not counted |
| `test_backoff` | delays 30, 60, 120 … capped 600 |
| `test_strict_order_and_dependents` | failed row blocks only rows whose `depends_on` names it; order never changes |
| `test_reconciliation_table` | each table row of §1.6 → its action |
| `test_single_queue_lock` | second queue instance exits nonzero |
| `test_resume_equivalence_cpu` (06:528, D13) | tiny model 4 epochs; SIGKILL the subprocess after the epoch-2 checkpoint, resume in a new process (new hash seed) vs uninterrupted → bitwise-equal weights and `train_log.csv` minus timing columns; `mediators.jsonl` equal (owned with train/checkpoint.py) |

### 2.2 GPU smoke (`tools/smoke.py --phase p1`, marker `gpu`) — **G2 prerequisite**

Pinned (06:535–540): "for each (backbone × domain) shape appearing in the phase, run ~50 training
steps + 1 mediator snapshot + feature cache + 1 probe fit + a kill/resume cycle, assert: no NaN,
peak VRAM within 10% of the phase's planning number, all expected artifacts exist and validate
against schemas". P1 covers all 3 families × all slots (shape pass, 05:425–433), so ≤ 12 shapes
→ ≈ 75 s each to fit 15 min. PROPOSED: feature cache over the 2,048 medprobe set only; VRAM
planning number = constraints.md:22 (1.12 GiB at b256) for B1-CIFAR and the 3.3 GiB envelope
(A12, CR:750–757) elsewhere; kill = `killpg(SIGKILL)` after the first checkpoint, then relaunch
through the real queue path (exercises 06:617–621); on pass write `results/smoke/p1.json`
{commit (full sha), utc, shapes, peak_vram_gib per shape, pass} and a ledger line; charge
`reserve:smoke`. GPU device determinism variant of the resume test runs here (D13).

### 2.3 Preflight (§7.3) — exercised by the unit tests above plus one real run of `run.py
--preflight-only` (PROPOSED flag) at P1 start, output pasted into the ledger.

---

## 3. Class-D items in this area (CR §5, CR:1479–1505)

| Item | Audit source (verbatim, abridged) | RECOMMENDED rule | Why | User? |
|---|---|---|---|---|
| **D04** results schema/key/flags/enum (`56-E22, C7, C10, C11, C26`) | "The dedupe key (05:752) lacks `metric` … the second metric write **errors on the first evaluation of every run** … `status=flagged_degenerate` … needs an edit to rows already written … `realized_unstable_count` is an `int` that holds NaN" (A-56:479–491); C7 "06:340 `queued\|running\|done\|failed`" vs the diagram (A-56:581) | key = `(run_id, endpoint, probe_seed, layer, checkpoint, metric)`; flags in append-only `results/flags.csv` (row_id, flag, reason, utc); `status.json` enum = §1.6 `STATES`; col 26 written as `""` when NaN, read as pandas `Int64` | 05:971 key collides on `linear` (top1+balanced) and `retrieval` (mrr+top1, 05 col 14) today | no |
| **D06** eval idempotency, torn tail (`56-E23`) | "An eval that crashes after writing some of its rows can never finish, because 'second write is an error' … stage rows in `runs/{id}/rows.csv`; append them under the lock with skip-if-identical; on startup, truncate a last line that has no trailing newline" (A-56:492–497) | adopt as written; identical = same row_id **and** same bytes; same row_id with different bytes stays an error | keeps 05:971's "error, not overwrite" for real conflicts | no |
| **D07** resume after sleep (`56-E25`) | "The heartbeat is stale after any suspend longer than 5 min … Three suspends in one night would mark a healthy run `failed` … detect a suspend by comparing the drift between `CLOCK_BOOTTIME` and `CLOCK_MONOTONIC`; a suspend-caused interruption is not an attempt; the attempt counter resets whenever a new checkpoint is written" (A-56:504–509) | heartbeat age on CLOCK_MONOTONIC (a suspend alone never looks like a hang); offset growth > 5 s during the child's life → cause=suspend, not counted; reset on checkpoint progress | both clocks verified present; s2idle only | no |
| **D08** inhibition + lid policy (`56-E26`) | "This laptop runs **Void Linux with runit + elogind** … `LidSwitchIgnoreInhibited=yes` means **a lid close suspends even while a `sleep` inhibitor is held** … Pin: `elogind-inhibit --what=sleep:idle:handle-lid-switch`, plus a runit service" (A-56:510–513) | `elogind-inhibit --what=sleep:idle[:handle-lid-switch] --mode=block`, re-exec by `tools/runqueue.py`; **no runit service for G2** (manual start) | facts re-verified §0; a service needs root and the user's no-background-services rule | **yes**: lid close = (1) ignored while the queue runs (recommended: a suspend costs a CUDA context per close; thermals are monitored) or (2) suspends and resumes on wake. Also: runit service or manual start |
| **D09** best.pt / rotation / dir fsync (`56-E27, C29`) | "The 10-min rule … could skip the best epoch. Between '`last→prev`' and '`tmp→last`' there is no `last.pt` … 06 has no directory fsync, while 02:516 does" (A-56:514–521) | `best.pt` written at every improvement (weights-only, own tmp+rename); rotation: `os.replace(last, prev)` then `os.replace(tmp, last)`, then fsync dir (02:610–612); validator order `last → prev` (02:617–619), and `.tmp.pt` is only a diagnostic, never loaded (it may predate its fsync) | 02 §8.3 is [PIN:G3] and already fsyncs the dir; loading an unverified tmp adds a corrupt-load path for ≤ 1 checkpoint of benefit | no |
| **D10** half-finished runs (`56-E28`) | "Pin a reconciliation table over (status.json, PID alive, `last.pt`/`.tmp.pt` present, rows present, features cached), with one action per combination" (A-56:522–523) | the §1.6 table | restart after reboot must be exact (06:600–602) | no |
| **D12** retention / watchdog (`56-E30, B6, 02-C16, C30`) | "an Arm-P checkpoint is ≈ 65–94 MB … ≈ 48 GB of checkpoints … ≈ 57 GB against 'everything ≤ 60 GB' … the watchdog would not notice" (A-56:213–219); "best.pt weights-only, and last.pt deleted at done; sweep runs keep only metrics.json; watchdog checks `du` of `data/ runs/ results/` against 60 GB" (A-56:527–531); 02 audit ≈ 66 GB unpruned vs ≈ 29 GB pruned (audit-02:262–274) | adopt: at `done` keep weights-only `primary.pt` (+ seed-0 `hfix.pt`; Arm R `init.pt`), delete `last.pt`/`prev.pt` after rows verified; sweep runs keep `metrics.json` + logs; usage warn 50 GB / halt 58 GB on `data runs results` | measured 450 GB free makes free-space rules inert; data already 11.4 GB | no |
| **D13** determinism test (`56-E31, C9`) | "Not stated: which device …; that `train_log.csv` contains wall-clock and img/s columns (C9); that `warn_only=True` … permits a nondeterministic residue. Pin: compare the weights plus the train_log columns other than timing; the test runs on GPU at P1" (A-56:535–537) | CPU variant in `make check` (bitwise, two processes) + GPU variant in the P1 smoke; both exclude timing columns | C9: 06:528 asks bitwise equality of a file holding img/s | no |
| **D14** fingerprint contents; update hold (`56-E32, S23, C25`) | "Void is a rolling-release distro: `xbps-install -Su` can change the driver in the middle of the grid. Pin: the fingerprint fields and their serialization; hold `nvidia` and `linux` packages during P2–P6; a change is a cohort boundary: allowed, recorded in the ledger, and never silent" (A-56:538–543) | fields §1.2; mismatch → PF11 blocks the queue until a dated ledger entry records the new cohort and rewrites `env_baseline.json` (refuse = 06:549–550; allowed-and-disclosed = 06:143–146); hold = `xbps-pkgdb -m hold nvidia linux6.18 linux` (root, user) before P1 | the driver and kernel already changed on 2026-11-12, after the bench; no hold is set | **yes**: hold updates for the window (P1–P6) |
| **D15** GPU-idle check (`56-E35`) | "On a laptop, a plain `nvidia-smi` lists display processes. Pin: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is empty" (A-56:552–554) | adopt (PF10) | verified: Xorg listed by plain nvidia-smi, compute-apps empty | no |
| **D16** P1 preflight baseline (`56-E36`) | "P1 runs before there is a gate-3 manifest or fingerprint … Pin: during P1, check against the G1 tag commit and the fingerprint recorded at G1" (A-56:555–557) | no fingerprint was recorded at G1 → record `results/env_baseline.json` before the first P1 run; "G1 tag commit" read as PF03 (ancestor) + PF05, while PF02 pins HEAD to the P1 smoke commit; P1 configs checked against `configs/runs/MANIFEST-p1.sha256` | the Phase-2 code cannot be the G1 commit | no |
| **D18** nvidia-smi names (`56-E40`) | "The installed driver accepts both `clocks_throttle_reasons.*` … and `clocks_event_reasons.*` … Pin one name, and record the driver version" (A-56:563–565) | `clocks_event_reasons.*` (header-canonical); driver `595.112.07` in fingerprint | verified header output | no |
| **D20** supervisor give-up (`02-#32, 56-C8`) | 02 audit: "After 5 consecutive restarts with no new checkpoint, mark the run `stuck` … Never restart from scratch" (audit-02:715–717); C8: 02 backoff unbounded vs 06 ≤ 3 (A-56:582) | 06's count stands (CR:1500): 3 auto-resumes, 4th counted no-progress interruption → `failed`; backoff 30 s·2^(k−1) ≤ 600 s; P1 timing rows `max_resumes=1` (A12) | merges 06's count with 02-#32's progress reset; 05:882 "(3 attempts)" = 3 resumes | no |
| **D22** what is a run; clocks and categories (`56-E18, E19`) | "a run = one run_id lineage of training steps; continuations are a second budget category under the same run_id; an expected-rows function `expected_rows(run)` lives in `runner/`" (A-56:458–461); "Pin two clocks, and the categories `matrix:rowN \| tuning \| continuation \| reserve:{g2-debug, alt-timing, smoke, reexec, lost}`" (A-56:464) | §1.8: budget clock = suspend-excluded wall time per attempt (incl. lost work); cap clock = CUDA events; `results/budget.csv` | the 240/300 caps are spent GPU time; cap_S is a matching quantity | no |
| **D23** clean tree vs results/ (`56-E20`) | "`.gitignore` ignores `runs/` but not `results/` … `git status` is dirty after the first run, and preflight … **refuses every later launch**. Pin: 'clean' = `git status --porcelain -- src tools tests configs/base configs/datasets configs/backbones configs/arms pyproject.toml uv.lock` is empty" (A-56:468–472) | PF01 scope (adds `configs/mu`, `.python-version`, `Makefile`, `prereg`, `--untracked-files=all`; `configs/base.yaml` is a file per 05:165) | `results/` and `configs/{runs,derived}/` are hash-checked instead (PF07) | no |

---

## 4. Conflicts / gaps still open

| # | Conflict or gap | Refs | Binding pick / recommendation |
|---|---|---|---|
| K1 | TensorBoard is required by text but would break the freeze: 06 says it "is added in the task that first logs scalars"; 06 §4 has `tb/`; 02 §1.7 "CSV/JSON + TensorBoard"; constraints "CSV/JSON logs + TensorBoard" | 06:102–104, 06:360, 06:368–371; 02:231–232; constraints.md:59–60 vs MANIFEST l.124 (`uv.lock`), verify.py:104 | constraints names TB as allowed local tracking, not a MUST. Recommend no TB in Phase 2 (§1.1). Adding it = amendment (A07). **Tell the user** |
| K2 | NTP assumed on; it is off, with ≈ 328 s skew measured | 06:625–626; gate-ledger:457; prereg:341 | **user**: enable chronyd or log the offset at gates |
| K3 | systemd-inhibit and a systemd user unit vs runit/elogind | 06:602–604, 06:613–616 | elogind-inhibit (D08); manual start |
| K4 | "95 GB free" vs 450 GB measured; data 11.4 GB vs "~7 GB + ~2 GB" | constraints.md:16; 06:630, 06:638–639 | constraints (rank 1) keeps the 60 GB usage cap; add the usage watchdog (D12) |
| K5 | Attempt count wording | 06:587–593, 06:607–609 ("fourth failure"); 05:882 ("3 attempts"); 02:661–663 (unbounded backoff) | 06 wins on lifecycle (06:301–303): 3 auto-resumes; D20 |
| K6 | Fingerprint change: refuse vs allow-and-disclose; field list in three places | 06:143–146 vs 06:549–550 (C25); 06:140–142 vs 06:557 vs 04:131 | D14 rule; union of fields (§1.2) |
| K7 | Preflight baselines that do not exist in P1 (G3 manifest, G3 fingerprint) | 06:545–550 | D16 |
| K8 | The reference commit for `code_commit`: 05 says the preflight "accepts a new `code_commit` only for a run config that carries the amendment number", and 06 requires smoke on "the exact commit" — 06 §7.3 has no commit check | 05:362–366; 06:538–540; 06:544–551 | PF02 (PROPOSED): HEAD == phase smoke commit, else amendment number |
| K9 | Derived files "match their ledger record", but the ledger is markdown | 06:546–548; 05:191–197 | PROPOSED `results/derived.csv` machine record, cited by the ledger (LATER) |
| K10 | Amendment tag/manifest grammar: "newest amendment tag's message" is specified only by the `prereg-v1` example; amendments use `MANIFEST-v1.{n}` and `prereg-v1.{n}`, amendment 0 uses `prereg-v1.0.x` with an unchanged manifest; verify defaults to `MANIFEST-v1` | 06:564; prereg:364–366, 376–381; gate-ledger:536–540; verify.py:96 | PF04 regex + version sort + pass `--manifest` for n ≥ 1 |
| K11 | `sha256(prereg/preregistration.md)` is in the tag message but in no automated check (prereg.md is not in the manifest) | tag message; MANIFEST | PF04b (PROPOSED, cheap) |
| K12 | `status.json` enum (4 states) vs the diagram (9); and two writers (trainer heartbeat, queue state) | 06:354 vs 06:584–595 (C7); 06:605 | §1.6 STATES + single-writer handoff |
| K13 | nvidia-smi timestamps are local time; 06 requires UTC | 06:625 vs verified output | `TZ=UTC` + ISO-Z conversion |
| K14 | `queue.csv` has no pinned location or schema, and P1 has no queue | 06:199, 06:598; 05:314, 05:499 | PROPOSED `configs/queues/p1.csv` (§1.6) |
| K15 | Smoke VRAM "within 10% of the phase's planning number": in P1 only B1-CIFAR has one | 06:537; constraints.md:22 | 3.3 GiB envelope elsewhere (A12) |
| K16 | `median_sm_clock_mhz`, `throttle_pct` sample filter and "cold-GPU SM clock" are undefined; idle samples sit at 210 MHz | 06:418–423; 05 cols 21–22 | §1.3 PROPOSED (util ≥ 50; minutes 0–5 of the re-bench) |
| K17 | Heartbeat by thread vs a hung CUDA call; long non-step phases (validation, extraction) | 06:605–607 | beats from the main thread at every loop boundary |
| K18 | Retention: 06 keeps `last.pt` + `best.pt` per finished run; that totals ≈ 57 GB of 60 | 06:635–636, 02:616–617 vs A-56:213–219 | D12 |
| K19 | Validator fallback `last → prev` (02) vs `last → .tmp → prev` (audit) | 02:617–619 vs A-56:520 | 02 (PIN:G3): D09 |
| K20 | `config_hash` = sha256-12 of the `config.yaml` file bytes (05 col 27) vs "sha256 of canonical JSON of the resolved config" (audit E21); and what "the config" is once `lr`/cap live in `configs/derived/` | 05:1005 col 27; A-56:477 | 05 schema binds: hash the bytes of `runs/{id}/config.yaml`, which run.py writes as the merged (frozen + derived) resolved YAML (resolver digest) |
| K21 | Driver and kernel changed on 2026-11-12, after the 2026-11-08 bench; the driver version is recorded nowhere in the repo | xbps install-date; constraints.md:13 | record it in the P1 baseline; P1's re-bench supersedes the bench (05:409–414) |
| K22 | 06's GPU-seconds wording elsewhere is settled (Flag 5 closed, A54 applied at 06:705–707); A35's stream 4 was "sweep" in the register but is "library globals" in 06/02 at HEAD | CR:1043–1057 vs 06:467–477, 02:557–560 | HEAD text binds (review r1 fix, 06:780–784) |

Applied-check of CR §3.4 and the 06 parts of other A-items: **A54** applied verbatim (06:705–707);
**A36** 06 part applied (06:549 "the gate-1 hash check (`jepa_mu.mu.verify`) passes"); **A05**
applied (06:545–548); **A35** applied with stream 4 renamed (K22); **A13** applied (Flag 3,
06:696–698); **A09/A10** applied in 05 (05:882–891, 05:893–897, 05:911–916); **A08** applied
(05:362–366). Nothing in CR §3.4 is missing from 06.

---

## 5. Existing code it consumes (exact, at HEAD)

| Symbol | Signature / value | Ref |
|---|---|---|
| verify CLI | `python -I -m jepa_mu.mu.verify [--hash-only] [--repo-root P] [--manifest P] [--out P] [--data-root P] [--fixture P]` | verify.py:312–320 |
| exit codes | `return 1 if problems else 0`; `ap.error(...)` → argparse exit 2 (fixture+data-root; full mode with foreign repo-root) | verify.py:349, 322–327 |
| output lines | `MISMATCH <path>`, `MISSING <path>`, `UNLISTED <path>`, `RERUN-DIFFERS <path>`, printed one per line on stdout | verify.py:6–11, 347–348 |
| `--hash-only` | runs check 1 only; missing manifest = failure; imports no certified code beyond `utils/hashing` | verify.py:41–45, 334–335 |
| `REPO_ROOT` | `Path(__file__).resolve().parents[3]` | verify.py:93 |
| `MANIFEST` | `Path("prereg/MANIFEST-v1.sha256")` | verify.py:96 |
| `CERTIFIED_FILES` | `("uv.lock", "prereg/predictions-v1.csv", "prereg/recipes-v1.csv")`; globs `("data/manifests/*.json",)`; trees `("prereg/mu-v1",)` | verify.py:104–106 |
| `frozen_paths` | `def frozen_paths(repo_root: Path = REPO_ROOT) -> list[Path]` (absolute, sorted by rel path; 21 paths today) | verify.py:170 |
| `read_sha256_file` | `def read_sha256_file(path: Path) -> dict[str, str]` (raises on malformed/duplicate) | verify.py:227 |
| `required_paths` | `def required_paths(repo_root: Path = REPO_ROOT) -> list[str]` | verify.py:252 |
| `check_manifest` | `def check_manifest(repo_root: Path, manifest: Path) -> list[str]` | verify.py:266 |
| `main` | `def main(argv: Sequence[str] \| None = None) -> int` (importing it is safe; calling it without `--hash-only` imports `predict`, verify.py:340 — never in-process) | verify.py:311 |
| `sha256_file` | `def sha256_file(path: Path) -> str` (1 MiB chunks) | hashing.py:17 |
| `canonical_json` | `def canonical_json(obj: Any) -> str` (sorted keys, `,`/`:`, floats `%.12g`, NaN/inf raise `ValueError`, non-str keys raise `TypeError`, trailing `\n`) | hashing.py:53, 26–50 |
| `write_sha256_manifest` | `def write_sha256_manifest(paths: Iterable[Path], root: Path, out: Path) -> str` (returns sha256 of the written manifest) — usable for `MANIFEST-p1.sha256` | hashing.py:64 |
| `strict_yaml_load` | `def strict_yaml_load(path: Path) -> dict` (safe_load + duplicate-key rejection; torch-free) — the runner may import it, or own its loader (06:218 "It uses its own YAML loader") | models/recipes.py:105 |
| predict thread pins | `os.environ["OMP_NUM_THREADS"] = "1"` etc. at import | predict.py:110–112 (never import) |
| package inits | all import-free (`__version__ = "0.1.0"` only) | `__init__.py:8`, utils/models/data `__init__.py` |
| pytest config | `addopts = "-m 'not network'"`; marker `network` | pyproject.toml:48–53 |
| `make check` | `uv run --frozen ruff check . && uv run --frozen ruff format --check . && uv run --frozen pytest -q` | Makefile:3–4 |
| env guard | `torch.__version__ == "2.15.0+cu132"`, `torch.version.cuda == "13.2"` | tests/test_env.py:4–8 |
| subprocess import-guard pattern | `subprocess.run([sys.executable, "-I", "-c", code], check=True)` with a `sys.modules` assertion | tests/models/test_models.py:126–133 |
| .gitignore | `.venv/ runs/ data/* !data/manifests/ __pycache__/ *.pt *.ckpt third_party/ .pytest_cache/ .ruff_cache/` (`results/` and `configs/` tracked) | .gitignore:1–10 |
| bench | `tools/bench_gpu.py` 99 lines, "kept verbatim" (pyproject.toml:60–63); the 1 h re-bench is a new variant tool, not an edit | tools/bench_gpu.py |
| Python | `.python-version` = `3.12`; `requires-python = "==3.12.*"` | pyproject.toml:5 |

**Validated here (output seen):** every §0 row; installed == lock; manifest/prereg hashes == tag
message; tag reachable; `verify --hash-only` rc 0; importing verify/hashing/recipes leaves predict
and numpy unloaded; frozen_paths list. **Not validated:** no test suite run; no CUDA; no
inhibitor taken (polkit for `handle-lid-switch` unknown); nvml bitmask values not decoded (the
named Active/Not Active fields are used instead); all PROPOSED values are unmeasured choices.
