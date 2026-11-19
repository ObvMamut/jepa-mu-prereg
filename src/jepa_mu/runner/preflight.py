"""The launch preflight, PF01-PF11 (06 §7.3 in full plus Phase-2 checks 1-2; digest 06 §1.5,
D15, D16, D23).

What it proves, and why before every GPU run
--------------------------------------------
The study is pre-registered: the μ pipeline, its predictions, the pre-registration text and
``uv.lock`` were frozen at tag ``prereg-v1``. A training run is only evidence if it ran on that
frozen state, on the certified packages, in the environment the baseline recorded. So
``runner.run`` calls :func:`preflight` at every process start and refuses to train (exit 3,
ruling R17) unless every check passes. Each failure is one line
``PREFLIGHT-FAIL <PFxx> <detail>``, and **all checks run**, with no short-circuit: one launch
shows everything that is wrong, and the queue skips nothing silently (06:604-605).

======  =====================================================================================
PF01    clean tree over :data:`CLEAN_SCOPE`: no modified, untracked or *ignored* path (only
        ``__pycache__/`` and ``*.pyc`` are allowed to be ignored), and no index entry hidden
        from ``git status`` by assume-unchanged or skip-worktree. ``results/`` and
        ``configs/{runs,derived}/`` are outside the scope: runs write results, so those are
        hash-checked instead (D23).
PF02    ``HEAD`` == the expected commit (the queue's start commit / the phase's smoke commit).
PF03    ``prereg-v1`` is an annotated tag, an ancestor of ``HEAD``, and peels to
        :data:`TAG_COMMIT`.
PF04    the manifest named in the newest ``prereg-v1[.n...]`` tag merged into ``HEAD`` hashes
        to the value in that tag's message (check 2, 06:614-618).
PF04b   ``prereg/preregistration.md`` hashes to the value in the tag message (it is not in the
        manifest, so nothing else checks it).
PF05    the gate-1 hash check: ``jepa_mu.mu.verify --hash-only`` in a clean ``env -i``
        subprocess, exit 0 (prereg:280-290). Never imported in-process: verify imports
        ``mu.predict`` on some paths, which pins BLAS threads process-wide (06:216). Run with
        ``uv run --frozen --offline --no-sync``: a plain ``uv run`` syncs the venv first, and
        a preflight must never repair what it is checking.
PF06    installed packages == ``uv.lock`` (check 1), and the interpreter is the repo's venv.
PF07    the run's config bytes match its entry in the config manifest (P1:
        ``configs/runs/MANIFEST-p1.sha256``, ruling R19), and that manifest is committed.
PF07b   the run's derived layer (Phase 3; D G-11, plan R20): when ``required_derived`` of its
        typed config is non-empty (a P final, an S sweep point, an S final),
        ``configs/derived/{id}.json`` holds exactly those keys and its sha256 is its
        ``results/derived.csv`` row's. Vacuous for P1, P sweeps, anchors and Arm R, and for a
        phase smoke's start (``smoke``: ``runner.run --smoke-steps``, ruling R-T21b), which
        reads the frozen layer only: the derived files of the phase it smokes do not exist yet
        (an S sweep point's cap comes after the P finals).
PF08    the disk watchdog is not at ``halt``.
PF09    on AC power: some power supply has ``type == "Mains"`` and ``online == "1"``.
PF10    the GPU is idle: ``nvidia-smi --query-compute-apps=pid`` prints nothing. A plain
        ``nvidia-smi`` lists Xorg on this laptop, so it cannot be used (D15).
PF11    the environment fingerprint equals ``results/env_baseline.json`` (D14, D16).
======  =====================================================================================

Lines are reported in the table's order, but PF05 is *evaluated* last
(:data:`EVAL_ORDER`). It is the only check that launches other code (``uv``), so everything
that reads the venv and the environment (PF06, the PF11 fingerprint) is read before it runs.
That is a second safeguard after ``--no-sync``.

Every external effect is injectable through :class:`PreflightContext` (the sysfs root, the
``nvidia-smi`` runner, the verify runner, the disk check), so the unit tests run all eleven
checks on CPU without touching the GPU, the power supply or the real disk.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jepa_mu.monitor import disk
from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner.env import (
    BASELINE_REL,
    NVIDIA_SMI,
    NVIDIA_TIMEOUT_S,
    NvidiaSmiError,
    changed_fields,
    check_installed,
    env_fingerprint,
    fingerprint_fields,
    nvidia_env,
    nvidia_query,
    tail_text,
)
from jepa_mu.runner.plan import RUN_ID_RE
from jepa_mu.runner.resolve import REPO_ROOT, ConfigError, derived_path, repo_path, required_derived
from jepa_mu.runner.sweep import DERIVED_REL, SweepError, derived_record, read_frozen_config
from jepa_mu.utils.hashing import sha256_file

CLEAN_SCOPE = ("src", "tools", "tests", "configs/base.yaml", "configs/datasets",
               "configs/backbones", "configs/arms", "configs/mu", "configs/queues",
               "pyproject.toml", "uv.lock", ".python-version", "Makefile", "prereg")  # fmt: skip
TAG = "prereg-v1"
TAG_COMMIT = "8051120b2a9126be18909a6e428120b18c9b2bf3"
PREREG_DOC = "prereg/preregistration.md"
DEFAULT_MANIFEST = "MANIFEST-v1"  # verify's default; a tag naming it needs no --manifest

# The amendment grammar (prereg:364-381): tags prereg-v1, prereg-v1.0.1, prereg-v1.1, ...;
# manifests MANIFEST-v1, MANIFEST-v1.0.1, MANIFEST-v1.1, ... (file prereg/<name>.sha256).
TAG_NAME_RE = re.compile(r"prereg-v1(?:\.\d+)*")
MANIFEST_NAME_RE = re.compile(r"MANIFEST-v1(?:\.\d+)*")
HASH_LINE_RE = re.compile(r"sha256\(([^()\s]+)\)=([0-9a-f]{64})")
SHA256_LINE_RE = re.compile(r"([0-9a-f]{64})  (\S.*)")

GIT_TIMEOUT_S = 60
VERIFY_TIMEOUT_S = 600


@dataclass(frozen=True)
class PreflightContext:
    repo_root: Path
    run_id: str | None  # None: no run config to check (PF07 is skipped)
    expected_commit: str | None  # full 40-hex sha; None: PF02 is skipped
    config_manifest: Path  # relative to repo_root, or absolute
    sysfs_power: Path = Path("/sys/class/power_supply")
    nvidia_smi: Callable[..., subprocess.CompletedProcess] = subprocess.run
    verify_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run
    disk_check: Callable[[Path], DiskState] = disk.check
    smoke: bool = False  # a --smoke-steps start (R-T21b): PF07b vacuous, no derived layer read


class GitError(RuntimeError):
    pass


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        raise GitError(f"git {' '.join(args)} did not run: {e}") from e


def _git_out(repo_root: Path, *args: str) -> str:
    r = _git(repo_root, *args)
    if r.returncode != 0:
        raise GitError(f"git {' '.join(args)} rc={r.returncode}: {tail_text(r.stderr)}")
    return r.stdout


def _version_key(name: str, prefix: str) -> tuple[int, ...]:
    return tuple(int(x) for x in name.removeprefix(prefix).split("."))


# --------------------------------------------------------------------------- tags and manifests


def merged_prereg_tags(repo_root: Path) -> list[str]:
    """``prereg-v1`` and its amendment tags merged into ``HEAD``, newest (highest version) first.

    Sorted here by numeric version tuple, not by ``git tag --sort=-v:refname``, so the user's git
    config (``versionsort.suffix``) cannot change the answer: ``prereg-v1`` < ``prereg-v1.0.1``
    < ``prereg-v1.0.2`` < ``prereg-v1.1``. Amendment 0 is filed before any GPU run and amendment
    1 at G3, so version order is also time order.
    """
    out = _git_out(repo_root, "tag", "--list", "--merged", "HEAD", TAG, f"{TAG}.*")
    names = [t for t in out.split() if TAG_NAME_RE.fullmatch(t)]
    return sorted(names, key=lambda t: _version_key(t, "prereg-v"), reverse=True)


def newest_prereg_tag(repo_root: Path) -> str:
    """The newest of ``prereg-v1`` / ``prereg-v1.*`` merged into ``HEAD`` (version sort)."""
    tags = merged_prereg_tags(repo_root)
    if not tags:
        raise LookupError(f"no {TAG} tag is merged into HEAD")
    return tags[0]


def tag_hashes(repo_root: Path, tag: str) -> dict[str, str]:
    """``{name: hex}`` from every ``sha256(<name>)=<64 hex>`` in an annotated tag's message."""
    ref = f"refs/tags/{tag}"
    kind = _git_out(repo_root, "cat-file", "-t", ref).strip()
    if kind != "tag":
        raise LookupError(f"tag {tag} is not annotated (cat-file -t = {kind})")
    body = _git_out(repo_root, "cat-file", "-p", ref)
    message = body.split("\n\n", 1)[1] if "\n\n" in body else ""
    hashes: dict[str, str] = {}
    for name, value in HASH_LINE_RE.findall(message):
        if hashes.get(name, value) != value:
            raise ValueError(f"tag {tag} gives two different sha256 values for {name}")
        hashes[name] = value
    return hashes


def _manifest_names(hashes: dict[str, str]) -> list[str]:
    names = [n for n in hashes if MANIFEST_NAME_RE.fullmatch(n)]
    return sorted(names, key=lambda n: _version_key(n, "MANIFEST-v"))


def verify_manifest_arg(repo_root: Path) -> str | None:
    """The ``--manifest`` verify needs: the highest-version manifest the newest tag names, or
    ``None`` for ``MANIFEST-v1`` (verify's default). ``None`` too when the tag cannot be read:
    PF04 reports that, and PF05 still checks the default manifest."""
    try:
        names = _manifest_names(tag_hashes(repo_root, newest_prereg_tag(repo_root)))
    except (GitError, LookupError, ValueError):
        return None
    if not names or names[-1] == DEFAULT_MANIFEST:
        return None
    return f"prereg/{names[-1]}.sha256"


def verify_argv(home: str, path: str, manifest: str | None = None) -> list[str]:
    """The gate-1 hash check exactly as prereg:280-290 prints it, plus two controller rulings:
    ``--offline`` (no network inside a GPU queue's preflight) and ``--no-sync`` (``uv run``
    otherwise syncs the venv, which would repair a drifted environment before PF06 and PF11 read
    it). ``env -i`` empties the environment; ``HOME`` and ``PATH`` let ``uv`` find its cache and
    the interpreter."""
    return [
        "env", "-i", f"HOME={home}", f"PATH={path}",
        "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
        "uv", "run", "--frozen", "--offline", "--no-sync",
        "python", "-I", "-m", "jepa_mu.mu.verify", "--hash-only",
        *(["--manifest", manifest] if manifest else []),
    ]  # fmt: skip


def read_sha256_manifest(path: Path) -> dict[str, str]:
    """``{relative path: hex}`` from a ``sha256sum``-format file (``<hex>  <path>`` per line);
    a malformed or duplicate line raises ``ValueError``. (``mu.verify`` has the same reader, but
    Phase-2 code never imports verify.)"""
    out: dict[str, str] = {}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        m = SHA256_LINE_RE.fullmatch(line)
        if m is None:
            raise ValueError(f"{path}:{i}: not a '<sha256>  <path>' line")
        digest, rel = m.groups()
        if rel in out:
            raise ValueError(f"{path}:{i}: duplicate entry {rel}")
        out[rel] = digest
    return out


# --------------------------------------------------------------------------- the checks


def _ignorable(path: str) -> bool:
    """Ignored paths PF01 tolerates under the scope: bytecode caches, which Python writes on
    every import and which never change what runs."""
    path = path.strip('"')
    return "__pycache__" in path.rstrip("/").split("/") or path.endswith(".pyc")


def _pf01_clean_tree(ctx: PreflightContext) -> list[str]:
    """Three ways a changed file can hide from a plain ``git status --porcelain``, all closed:

    * untracked files (``--untracked-files=all`` lists each one, not just its directory);
    * ignored files: the repo's ``.gitignore`` has unanchored patterns (``runs/``, ``*.pt``)
      that also match inside the scope, so a new ``src/x/runs/a.py`` would be invisible
      (``--ignored=matching``; only ``__pycache__/`` and ``*.pyc`` are tolerated);
    * index flags: ``git update-index --assume-unchanged`` / ``--skip-worktree`` make status
      skip a tracked file's edits, so ``git ls-files -v`` must show no lowercase or ``S`` tag.
    """
    try:
        status = _git_out(
            ctx.repo_root, "status", "--porcelain=v1", "--untracked-files=all",
            "--ignored=matching", "--", *CLEAN_SCOPE,
        )  # fmt: skip
        flags = _git_out(ctx.repo_root, "ls-files", "-v", "--", *CLEAN_SCOPE)
    except GitError as e:
        return [str(e)]
    lines = []
    for ln in status.splitlines():
        if not ln.strip():
            continue
        if ln.startswith("!! "):
            if not _ignorable(ln[3:]):
                lines.append(f"ignored file inside the clean scope: {ln[3:]}")
        else:
            lines.append(f"dirty: {ln}")
    for ln in flags.splitlines():
        tag, _, path = ln.partition(" ")
        if tag == "S":
            lines.append(f"skip-worktree flag hides {path} from git status")
        elif tag.islower():
            lines.append(f"assume-unchanged flag hides {path} from git status")
    return lines


def _pf02_commit(ctx: PreflightContext) -> list[str]:
    if ctx.expected_commit is None:
        return []
    try:
        head = _git_out(ctx.repo_root, "rev-parse", "HEAD").strip()
    except GitError as e:
        return [str(e)]
    if head != ctx.expected_commit:
        return [f"HEAD {head} != expected commit {ctx.expected_commit}"]
    return []


def _pf03_tag(ctx: PreflightContext) -> list[str]:
    ref = f"refs/tags/{TAG}"
    try:
        kind = _git(ctx.repo_root, "cat-file", "-t", ref)
        if kind.returncode != 0:
            return [f"tag {TAG} not found"]
        lines = []
        if kind.stdout.strip() != "tag":
            lines.append(f"tag {TAG} is not annotated (cat-file -t = {kind.stdout.strip()})")
        peeled = _git_out(ctx.repo_root, "rev-parse", f"{ref}^{{commit}}").strip()
        if peeled != TAG_COMMIT:
            lines.append(f"tag {TAG} peels to {peeled}, expected {TAG_COMMIT}")
        anc = _git(ctx.repo_root, "merge-base", "--is-ancestor", ref, "HEAD")
    except GitError as e:
        return [str(e)]
    if anc.returncode == 1:
        lines.append(f"tag {TAG} is not an ancestor of HEAD")
    elif anc.returncode != 0:
        lines.append(f"git merge-base rc={anc.returncode}: {tail_text(anc.stderr)}")
    return lines


def _pf04_manifest_vs_tag(ctx: PreflightContext) -> list[str]:
    """Every manifest the newest tag names must hash to the tag's value (amendment manifests are
    append-only, so an older one named again still matches); none named is a failure."""
    root = Path(ctx.repo_root)
    try:
        tag = newest_prereg_tag(root)
        names = _manifest_names(hashes := tag_hashes(root, tag))
    except (GitError, LookupError, ValueError) as e:
        return [str(e)]
    if not names:
        return [f"tag {tag} names no sha256(MANIFEST-v1[.n]) in its message"]
    lines = []
    for name in names:
        rel = f"prereg/{name}.sha256"
        if not (root / rel).is_file():
            lines.append(f"{rel} is missing (named by tag {tag})")
        elif (got := sha256_file(root / rel)) != hashes[name]:
            lines.append(f"sha256({rel})={got} != {hashes[name]} in tag {tag}")
    return lines


def _pf04b_prereg_vs_tag(ctx: PreflightContext) -> list[str]:
    """Compared with the newest merged tag whose message carries the preregistration line.

    Amendments are separate append-only files (prereg:364), so ``preregistration.md`` never
    legitimately changes, and an amendment tag need not repeat its hash (the ledger only says the
    amendment-0 tag "repeats the manifest hash"). The newest tag that does carry the line wins.
    """
    root = Path(ctx.repo_root)
    try:
        for tag in merged_prereg_tags(root):
            want = tag_hashes(root, tag).get(PREREG_DOC)
            if want is not None:
                break
        else:
            return [f"no {TAG} tag merged into HEAD names sha256({PREREG_DOC})"]
    except (GitError, LookupError, ValueError) as e:
        return [str(e)]
    if not (root / PREREG_DOC).is_file():
        return [f"{PREREG_DOC} is missing"]
    if (got := sha256_file(root / PREREG_DOC)) != want:
        return [f"sha256({PREREG_DOC})={got} != {want} in tag {tag}"]
    return []


def _pf05_verify(ctx: PreflightContext) -> list[str]:
    home = os.environ.get("HOME", str(Path.home()))
    argv = verify_argv(home, os.environ.get("PATH", os.defpath), verify_manifest_arg(ctx.repo_root))
    try:
        r = ctx.verify_runner(
            argv, cwd=ctx.repo_root, capture_output=True, text=True, timeout=VERIFY_TIMEOUT_S,
            check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        return [f"verify did not run: {e}"]
    if r.returncode == 0:
        return []
    if r.returncode == 1 and (lines := [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]):
        return lines  # MISMATCH / MISSING / UNLISTED <path>, one per line
    return [
        f"verify rc={r.returncode}: {tail_text(r.stderr) or tail_text(r.stdout) or '(no output)'}"
    ]


def _pf06_packages(ctx: PreflightContext) -> list[str]:
    root = Path(ctx.repo_root)
    try:
        lines = check_installed(root / "uv.lock")
    except (OSError, ValueError) as e:  # tomllib.TOMLDecodeError is a ValueError
        lines = [f"cannot read uv.lock: {e}"]
    venv = root / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve():
        lines.append(f"interpreter prefix {sys.prefix} is not {venv}")
    return lines


def _pf07_run_config(ctx: PreflightContext) -> list[str]:
    """The run config is outside PF01's scope, so its bytes are pinned by the manifest instead;
    the manifest must then itself be committed (tracked, no local change), or an edited config
    plus an edited manifest would pass."""
    if ctx.run_id is None:
        return []
    if not RUN_ID_RE.fullmatch(ctx.run_id):
        return [f"run id {ctx.run_id!r} does not match the run-id grammar (05:115)"]
    root = Path(ctx.repo_root)
    manifest = (
        ctx.config_manifest if ctx.config_manifest.is_absolute() else root / ctx.config_manifest
    )
    if not manifest.is_file():
        return [f"config manifest {ctx.config_manifest} not found"]
    lines = []
    try:
        tracked = _git(root, "ls-files", "--error-unmatch", "--", str(manifest))
        status = _git(root, "status", "--porcelain", "--", str(manifest))
    except GitError as e:
        return [str(e)]
    if tracked.returncode != 0 or status.returncode != 0 or status.stdout.strip():
        lines.append(
            f"config manifest {ctx.config_manifest} is untracked or has uncommitted changes"
        )
    rel = f"configs/runs/{ctx.run_id}.yaml"
    try:
        want = read_sha256_manifest(manifest).get(rel)
    except (OSError, ValueError) as e:
        return [*lines, f"config manifest unreadable: {e}"]
    if want is None:
        lines.append(f"config manifest {ctx.config_manifest} has no entry for {rel}")
    elif not (root / rel).is_file():
        lines.append(f"{rel} is missing")
    elif (got := sha256_file(root / rel)) != want:
        lines.append(f"sha256({rel})={got} != {want} in {ctx.config_manifest}")
    return lines


def _pf07b_details(run_id: str, root: Path) -> list[str]:
    """PF07b's finding for ``run_id`` under ``root`` (it holds ``configs/`` and ``results/``,
    R21): at most one line, the first failing condition in this order: the config cannot be
    typed (so whether it needs a derived file is unknown: fail closed), the derived file is
    missing, its keys or values are not the kind's (``merge_derived``), it has no
    ``derived.csv`` row, its sha256 is not the row's.

    The config is read typed with root's own ``results/cells.csv`` (``read_frozen_config``),
    so a G3-swapped cell under a scratch root passes ``_check``; PF07 still hashes bytes only.
    Which kinds need a file is ``required_derived`` (R20), never "a field is null": a P
    final's ``compute_cap_gpu_s`` is null by design.
    """
    if not RUN_ID_RE.fullmatch(run_id):
        return [f"run id {run_id!r} does not match the run-id grammar (05:115)"]
    root = repo_path(root)
    try:
        cfg = read_frozen_config(run_id, root=root)
    except ConfigError as e:
        return [f"cannot type configs/runs/{run_id}.yaml, so its derived layer is unknown: {e}"]
    required = required_derived(cfg)
    if not required:
        return []
    path = derived_path(run_id, root)
    rel = path.relative_to(root)
    if not path.is_file():
        return [f"{rel} is missing: a {cfg.run.kind} {cfg.run.arm} run takes {sorted(required)}"]
    try:
        read_frozen_config(run_id, root=root, derived=path)
    except ConfigError as e:
        return [str(e)]
    try:
        record = derived_record(run_id, root=root)
    except SweepError as e:
        return [str(e)]
    if record is None:
        return [f"{rel} has no row in {DERIVED_REL}"]
    if (got := sha256_file(path)) != record["sha256"]:
        return [f"sha256({rel})={got} != {record['sha256']} in {DERIVED_REL}"]
    return []


def _pf07b_derived(ctx: PreflightContext) -> list[str]:
    if ctx.run_id is None or ctx.smoke:  # R-T21b: a smoke start reads the frozen layer only
        return []
    return _pf07b_details(ctx.run_id, ctx.repo_root)


def pf07b(run_id: str, *, root: Path = REPO_ROOT) -> list[str]:
    """PF07b on its own, as ``PREFLIGHT-FAIL PF07b <detail>`` lines (``[]`` = clear): the CPU
    rehearsal's driver calls it for every train row under its scratch ``root``, since a CPU
    child's own preflight is test-skipped (I17)."""
    return [_fail_line("PF07b", d) for d in _pf07b_details(run_id, root)]


def _pf08_disk(ctx: PreflightContext) -> list[str]:
    try:
        state = ctx.disk_check(ctx.repo_root)
    except OSError as e:
        return [f"disk check failed: {e}"]
    return [f"disk halt: {state.detail}"] if state.level == "halt" else []


def _read_attr(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _pf09_ac_power(ctx: PreflightContext) -> list[str]:
    try:
        supplies = sorted(ctx.sysfs_power.iterdir())
    except OSError as e:
        return [f"not on AC power: cannot read {ctx.sysfs_power}: {e}"]
    mains = []
    for supply in supplies:
        if _read_attr(supply / "type") == "Mains":
            online = _read_attr(supply / "online")
            if online == "1":
                return []
            mains.append(f"{supply.name} online={online}")
    if mains:
        return [f"not on AC power: Mains supply {', '.join(mains)}"]
    return [f"not on AC power: no Mains supply under {ctx.sysfs_power}"]


def _pf10_gpu_idle(ctx: PreflightContext) -> list[str]:
    argv = [NVIDIA_SMI, "--query-compute-apps=pid", "--format=csv,noheader"]
    try:
        r = ctx.nvidia_smi(
            argv, env=nvidia_env(), capture_output=True, text=True, timeout=NVIDIA_TIMEOUT_S,
            check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        return [f"{NVIDIA_SMI} did not run: {e}"]
    if r.returncode != 0:
        return [f"{NVIDIA_SMI} rc={r.returncode}: {tail_text(r.stderr or r.stdout)}"]
    if pids := r.stdout.split():
        return [f"GPU busy: compute process pid(s) {' '.join(pids)}"]
    return []


def _pf11_fingerprint(ctx: PreflightContext) -> list[str]:
    root = Path(ctx.repo_root)
    path = root / BASELINE_REL
    if not path.is_file():
        return ["no baseline: run tools/env_baseline.py"]
    try:
        base = json.loads(path.read_text(encoding="utf-8"))
        want = base["fingerprint"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"unreadable baseline {BASELINE_REL}: {e!r}"]
    try:
        fields = fingerprint_fields(root, nvidia=lambda f: nvidia_query(f, runner=ctx.nvidia_smi))
    except (NvidiaSmiError, OSError) as e:
        return [f"cannot compute the env fingerprint: {e}"]
    got = env_fingerprint(fields)
    if got == want:
        return []
    old = base.get("fields")
    changed = ", ".join(changed_fields(old, fields)) if isinstance(old, dict) else "unknown"
    return [
        (
            f"env fingerprint {got} != baseline {want} (changed: {changed}); a new cohort needs "
            'a dated ledger entry, then tools/env_baseline.py --record --replace "<reason>"'
        )
    ]


CHECKS: dict[str, Callable[[PreflightContext], list[str]]] = {
    "PF01": _pf01_clean_tree,
    "PF02": _pf02_commit,
    "PF03": _pf03_tag,
    "PF04": _pf04_manifest_vs_tag,
    "PF04b": _pf04b_prereg_vs_tag,
    "PF05": _pf05_verify,
    "PF06": _pf06_packages,
    "PF07": _pf07_run_config,
    "PF07b": _pf07b_derived,
    "PF08": _pf08_disk,
    "PF09": _pf09_ac_power,
    "PF10": _pf10_gpu_idle,
    "PF11": _pf11_fingerprint,
}


# PF05 last: it is the only check that launches other code, so nothing it could touch is read
# after it (PF06 and the PF11 fingerprint read the venv; PF10 still precedes PF11).
EVAL_ORDER: tuple[str, ...] = (*(k for k in CHECKS if k != "PF05"), "PF05")


def preflight(ctx: PreflightContext) -> list[str]:
    """Run every check, none skipped because another failed; return one
    ``PREFLIGHT-FAIL <PFxx> <detail>`` line per failure (``[]`` = clear to launch).

    Checks are evaluated in :data:`EVAL_ORDER` and reported in :data:`CHECKS` order. A check
    reports the failures it anticipates (a missing file, a failed subprocess, a mismatch) as
    lines. Anything else is a bug and propagates: the run then exits as a crash, not as a clean
    refusal, so it cannot be mistaken for one.
    """
    found = {pf_id: CHECKS[pf_id](ctx) for pf_id in EVAL_ORDER}
    return [_fail_line(pf_id, detail) for pf_id in CHECKS for detail in found[pf_id]]


def _fail_line(pf_id: str, detail: str) -> str:
    """One report line; a multi-line detail is joined with `` | `` (one failure, one line)."""
    return f"PREFLIGHT-FAIL {pf_id} {' | '.join(detail.splitlines())}"
