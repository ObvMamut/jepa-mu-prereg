"""Environment fingerprint, installed-vs-lock check and the full preflight PF01-PF11.

Spec: plan Task 12; digest 06 §1.2 (fingerprint), §1.5 (the PF table), D15 (GPU idle), D16
(P1 baseline), D23 (clean-tree scope); controller rulings for this task (``--offline`` in the
verify argv; PF09 = a ``Mains`` supply with ``online == "1"``).

Nothing here runs ``nvidia-smi`` or touches CUDA: every nvidia-smi call goes through an injected
fake (:class:`FakeSmi`), and the suite hides the GPU (tests/conftest.py). ``jepa_mu.mu.verify``
runs only as a subprocess, always with ``uv run --no-sync`` so a test can never sync the venv.
"""

import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fixtures.cells import write_cells
from fixtures.grid_root import copy_p1_config, grid_config, make_root

from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner import env, plan
from jepa_mu.runner import preflight as pf
from jepa_mu.runner.env import (
    LOCK_CHECKED,
    NvidiaSmiError,
    check_installed,
    env_fingerprint,
    fingerprint_fields,
    lock_versions,
    nvidia_query,
    record_baseline,
)
from jepa_mu.runner.plan import GRID_CELLS_PRE_G3
from jepa_mu.runner.preflight import (
    CHECKS,
    PreflightContext,
    merged_prereg_tags,
    newest_prereg_tag,
    verify_argv,
    verify_manifest_arg,
)
from jepa_mu.runner.resolve import ConfigError, derived_path, read_run_config
from jepa_mu.runner.sweep import derived_table, write_derived
from jepa_mu.utils.hashing import canonical_json, sha256_file

REPO = Path(__file__).resolve().parents[2]
DRIVER = "595.112.07"
GPU_NAME = "NVIDIA GeForce RTX 3050 Laptop GPU"
RUN_ID = "p1-forda-b1-jepa-s0"
TEST_MANIFEST = Path("configs/runs/MANIFEST-test.sha256")

# Temp repos are built with a neutral git identity and no user/system config (signing, hooks).
GIT_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(cmd, env=GIT_ENV, check=True, capture_output=True, text=True).stdout


def init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q", "-b", "main")
    return path


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def commit_all(repo: Path, msg: str = "c") -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD").strip()


def ctx_for(root: Path, **kw) -> PreflightContext:
    kw = {"run_id": None, "expected_commit": None, "config_manifest": TEST_MANIFEST, **kw}
    return PreflightContext(repo_root=root, **kw)


class FakeSmi:
    """Stands in for ``subprocess.run`` on nvidia-smi argv lists; records every call."""

    def __init__(self, apps: str = "", rc: int = 0, driver: str = DRIVER):
        self.apps, self.rc, self.calls = apps, rc, []
        self.values = {"name": GPU_NAME, "driver_version": driver}

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        assert argv[0] == "nvidia-smi" and "-c" not in argv  # -c is --compute-mode, a setter
        assert kw["env"]["TZ"] == "UTC"
        query = argv[1]
        if query == "--query-compute-apps=pid":
            assert argv[2:] == ["--format=csv,noheader"]
            err = "NVIDIA-SMI has failed\n" if self.rc else ""
            return subprocess.CompletedProcess(argv, self.rc, self.apps, err)
        assert query.startswith("--query-gpu=") and argv[2:] == ["--format=csv,noheader,nounits"]
        row = ", ".join(self.values[f] for f in query.removeprefix("--query-gpu=").split(","))
        return subprocess.CompletedProcess(argv, 0, row + "\n", "")


class FakeVerify:
    def __init__(self, rc: int = 0, stdout: str = "", stderr: str = ""):
        self.rc, self.stdout, self.stderr, self.calls = rc, stdout, stderr, []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        return subprocess.CompletedProcess(argv, self.rc, self.stdout, self.stderr)


def fake_nvidia(driver: str = DRIVER):
    return lambda fields: nvidia_query(fields, runner=FakeSmi(driver=driver))


def make_sysfs(root: Path, supplies: dict[str, tuple[str, str | None]]) -> Path:
    for name, (typ, online) in supplies.items():
        write(root / name / "type", typ + "\n")
        if online is not None:
            write(root / name / "online", online + "\n")
    return root


THIS_LAPTOP = {
    "AC": ("Mains", "1"),
    "BAT0": ("Battery", None),
    "ucsi-source-psy-USBC000:001": ("USB", "0"),
    "ucsi-source-psy-USBC000:003": ("USB", "1"),
}


# --------------------------------------------------------------------------- env: lock + installed


def test_lock_versions_real(tmp_path):
    locked = lock_versions(REPO / "uv.lock")
    assert locked["numpy"] == "2.3.5"
    assert locked["torch"] == "2.15.0+cu132"
    assert check_installed(REPO / "uv.lock") == []

    fake = {n: locked[n] for n in LOCK_CHECKED} | {"numpy": "2.5.4"}
    lock = write(
        tmp_path / "uv.lock",
        "version = 1\n"
        + "".join(f'\n[[package]]\nname = "{n}"\nversion = "{v}"\n' for n, v in fake.items()),
    )
    assert check_installed(lock) == ["PKG-MISMATCH numpy installed=2.3.5 lock=2.5.4"]


def test_check_installed_missing_names(tmp_path):
    lock = write(
        tmp_path / "uv.lock", 'version = 1\n\n[[package]]\nname = "numpy"\nversion = "2.3.5"\n'
    )
    assert check_installed(lock, names=("numpy",)) == []
    assert check_installed(lock, names=("scipy",)) == [
        "PKG-MISMATCH scipy installed=1.17.1 lock=none"
    ]
    assert check_installed(lock, names=("no-such-pkg-x",)) == [
        "PKG-MISMATCH no-such-pkg-x installed=none lock=none"
    ]


# --------------------------------------------------------------------------- env: nvidia + fingerprint


def test_nvidia_query_argv_env_and_parse():
    smi = FakeSmi()
    assert nvidia_query(("name", "driver_version"), runner=smi) == {
        "name": GPU_NAME,
        "driver_version": DRIVER,
    }
    argv, kw = smi.calls[0]
    assert argv == [
        "nvidia-smi",
        "--query-gpu=name,driver_version",
        "--format=csv,noheader,nounits",
    ]
    assert kw["env"]["TZ"] == "UTC" and kw["capture_output"] and kw["text"]


@pytest.mark.parametrize(
    "result",
    [
        subprocess.CompletedProcess([], 9, "", "NVIDIA-SMI has failed\n"),
        subprocess.CompletedProcess([], 0, "", ""),  # no GPU row
        subprocess.CompletedProcess([], 0, "a, b\nc, d\n", ""),  # two GPUs
        subprocess.CompletedProcess([], 0, "only-one-value\n", ""),
        FileNotFoundError("nvidia-smi"),
        subprocess.TimeoutExpired("nvidia-smi", 30),
    ],
)
def test_nvidia_query_errors(result):
    def runner(argv, **kw):
        if isinstance(result, BaseException):
            raise result
        return result

    with pytest.raises(NvidiaSmiError):
        nvidia_query(("name", "driver_version"), runner=runner)


def test_fingerprint_stable_and_sensitive():
    fields = fingerprint_fields(REPO, nvidia=fake_nvidia())
    assert set(fields) == {
        "torch", "cuda", "cudnn", "gpu_name", "driver", "uv_lock_sha256", "packages", "python",
        "cpu_probe_threads",
    }  # fmt: skip
    assert fields["torch"] == "2.15.0+cu132" and fields["cuda"] == "13.2"
    assert fields["gpu_name"] == GPU_NAME and fields["driver"] == DRIVER
    assert fields["uv_lock_sha256"] == sha256_file(REPO / "uv.lock")
    assert fields["packages"] == {n: lock_versions(REPO / "uv.lock")[n] for n in LOCK_CHECKED}
    assert fields["cpu_probe_threads"] == 4  # the CPU stage's pin (A G-A17)
    assert fields["cudnn"] == lock_versions(REPO / "uv.lock")[env.CUDNN_DIST] == "9.26.0.51"

    fp = env_fingerprint(fields)
    assert len(fp) == 12 and int(fp, 16) >= 0
    assert fp == hashlib.sha256(canonical_json(fields).encode()).hexdigest()[:12]
    assert env_fingerprint(dict(reversed(list(fields.items())))) == fp  # key order irrelevant
    assert env_fingerprint(fingerprint_fields(REPO, nvidia=fake_nvidia())) == fp  # stable
    bumped = fingerprint_fields(REPO, nvidia=fake_nvidia("595.112.08"))
    assert env_fingerprint(bumped) != fp
    assert env.changed_fields(fields, bumped) == ["driver"]


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


@pytest.mark.parametrize("module", ["env", "preflight"])
def test_no_cuda_api_in_runner_env(module):
    """The fingerprint and the preflight read versions from package metadata and NVML only.

    ``torch.backends.cudnn.version()`` creates a CUDA context on first use (its compatibility
    check reads the device capability): in the queue process that context would hold VRAM and
    its own GPU-idle check would see it. Private ``torch._C`` APIs are out too (controller
    ruling). The suite hides the GPU, so a runtime check could not catch this; the source can.
    """
    tree = ast.parse((REPO / "src" / "jepa_mu" / "runner" / f"{module}.py").read_text())
    used = {_dotted(n) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    banned = ("torch.cuda", "torch.backends", "torch._C")
    assert not sorted(u for u in used if u.startswith(banned)), "CUDA-touching torch API used"


def test_record_baseline(tmp_path):
    path = tmp_path / "results" / "env_baseline.json"
    fields = fingerprint_fields(REPO, nvidia=fake_nvidia())
    rec = record_baseline(path, fields)
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == rec
    assert set(rec) == {"fields", "fingerprint", "recorded_utc"}
    assert rec["fingerprint"] == env_fingerprint(fields) and rec["recorded_utc"].endswith("Z")

    with pytest.raises(FileExistsError):
        record_baseline(path, fields)
    with pytest.raises(FileExistsError):
        record_baseline(path, fields, replace_reason="  ")
    assert json.loads(path.read_text(encoding="utf-8")) == rec  # untouched

    new_fields = fingerprint_fields(REPO, nvidia=fake_nvidia("595.112.08"))
    rec2 = record_baseline(path, new_fields, replace_reason="driver 595.112.08 (ledger 2026-12-01)")
    assert rec2["fingerprint"] == env_fingerprint(new_fields) != rec["fingerprint"]
    assert rec2["replaces"] == {
        "fingerprint": rec["fingerprint"],
        "recorded_utc": rec["recorded_utc"],
        "reason": "driver 595.112.08 (ledger 2026-12-01)",
    }


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"tool_{name}", REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_env_baseline_tool_refuses_overwrite(tmp_path, capsys):
    tool = _load_tool("env_baseline")
    out = write(tmp_path / "env_baseline.json", '{"fingerprint": "abc"}\n')
    assert tool.main(["--record", "--out", str(out)]) == 1  # refused before nvidia-smi is run
    assert out.read_text(encoding="utf-8") == '{"fingerprint": "abc"}\n'
    assert "--replace" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        tool.main(["--replace", "why"])  # --replace without --record
    assert e.value.code == 2


# --------------------------------------------------------------------------- PF05 argv


def test_verify_argv():
    assert verify_argv("/h", "/usr/bin") == [
        "env", "-i", "HOME=/h", "PATH=/usr/bin",
        "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
        "uv", "run", "--frozen", "--offline", "--no-sync",
        "python", "-I", "-m", "jepa_mu.mu.verify", "--hash-only",
    ]  # fmt: skip
    amended = verify_argv("/h", "/usr/bin", "prereg/MANIFEST-v1.1.sha256")
    assert amended[-3:] == ["--hash-only", "--manifest", "prereg/MANIFEST-v1.1.sha256"]


def _version(name: str, prefix: str) -> tuple[int, ...]:
    return tuple(int(x) for x in name.removeprefix(prefix).split("."))


def _newest_tag_manifests(repo: Path) -> tuple[str, dict[str, str]]:
    """Read from git, not through preflight's helpers: the highest-version ``prereg-v1[.n]`` tag
    merged into HEAD, and ``{name: hex}`` of the manifests its message names
    (``sha256(MANIFEST-v1[.n])=``), lowest version first."""
    listed = git(repo, "tag", "--list", "--merged", "HEAD", "prereg-v1", "prereg-v1.*").split()
    tag = max(
        (t for t in listed if re.fullmatch(r"prereg-v1(\.\d+)*", t)),
        key=lambda t: _version(t, "prereg-v"),
    )
    message = git(repo, "cat-file", "tag", tag)
    named = re.findall(r"sha256\((MANIFEST-v1(?:\.\d+)*)\)=([0-9a-f]{64})", message)
    return tag, dict(sorted(named, key=lambda kv: _version(kv[0], "MANIFEST-v")))


def test_pf05_forwarding(tmp_path):
    ctx = ctx_for(REPO, verify_runner=FakeVerify(1, "MISMATCH uv.lock\n"))
    assert CHECKS["PF05"](ctx) == ["MISMATCH uv.lock"]
    argv, kw = ctx.verify_runner.calls[0]
    home, path = os.environ.get("HOME", str(Path.home())), os.environ.get("PATH", os.defpath)
    # verify checks the highest manifest the newest merged tag names (prereg:364-381); MANIFEST-v1
    # is its default, so a tag naming no later one adds no --manifest. Read from git, so this
    # holds at every amendment the study tags (prereg-v1.1 at G3, then v1.2, ...).
    tag, named = _newest_tag_manifests(REPO)
    highest = list(named)[-1]
    want = None if highest == "MANIFEST-v1" else f"prereg/{highest}.sha256"
    assert argv == verify_argv(home, path, want) and kw["cwd"] == REPO, tag
    # and at prereg-v1's own commit, whose tag names MANIFEST-v1 only: no --manifest at all
    frozen = init_repo(tmp_path / "frozen")
    git(frozen, "fetch", "-q", "--no-tags", str(REPO), "refs/tags/prereg-v1:refs/tags/prereg-v1")
    git(frozen, "update-ref", "refs/heads/main", "refs/tags/prereg-v1^{commit}")
    frozen_tag, frozen_named = _newest_tag_manifests(frozen)
    assert (frozen_tag, list(frozen_named)) == ("prereg-v1", ["MANIFEST-v1"])
    at_v1 = ctx_for(frozen, verify_runner=FakeVerify(0))
    assert CHECKS["PF05"](at_v1) == []
    argv, kw = at_v1.verify_runner.calls[0]
    assert argv == verify_argv(home, path) and kw["cwd"] == frozen

    many = FakeVerify(1, "MISMATCH uv.lock\nMISSING prereg/x\n\nUNLISTED prereg/mu-v1/y\n")
    assert CHECKS["PF05"](ctx_for(REPO, verify_runner=many)) == [
        "MISMATCH uv.lock",
        "MISSING prereg/x",
        "UNLISTED prereg/mu-v1/y",
    ]

    usage = "usage: python -I -m jepa_mu.mu.verify [-h]\n"
    bad = FakeVerify(2, "", usage + "python -I -m jepa_mu.mu.verify: error: unrecognized x\n")
    (line,) = CHECKS["PF05"](ctx_for(REPO, verify_runner=bad))
    assert "rc=2" in line and line.endswith("error: unrecognized x") and "\n" not in line

    assert CHECKS["PF05"](ctx_for(REPO, verify_runner=FakeVerify(0))) == []


def test_pf05_real_verify():
    """The real subprocess with the real argv (``uv run --frozen --offline --no-sync``, so it
    cannot sync this worktree's venv): rc 0 at HEAD."""
    assert "--no-sync" in verify_argv("/h", "/p")
    assert CHECKS["PF05"](ctx_for(REPO, verify_runner=subprocess.run)) == []


# --------------------------------------------------------------------------- PF03 / PF04 / PF04b


def test_manifest_vs_tag_real():
    ctx = ctx_for(REPO)
    # The newest tag is whichever amendment the study tagged last (read from git), not a name
    # fixed here; it names at least one manifest, and each one checks against it (so PF04 below
    # verifies something).
    tag, named = _newest_tag_manifests(REPO)
    assert newest_prereg_tag(REPO) == tag and named
    for name, digest in named.items():
        assert sha256_file(REPO / "prereg" / f"{name}.sha256") == digest, (tag, name)
    assert CHECKS["PF03"](ctx) == []
    assert CHECKS["PF04"](ctx) == []
    assert CHECKS["PF04b"](ctx) == []


def _tagged_repo(tmp_path: Path) -> Path:
    """prereg-v1 (MANIFEST-v1 + prereg hashes), then prereg-v1.0.1 naming MANIFEST-v1.0.1 on
    main, and prereg-v1.0.2 on a side branch that HEAD does not contain."""
    repo = init_repo(tmp_path / "tagged")
    m1 = write(repo / "prereg" / "MANIFEST-v1.sha256", "0" * 64 + "  uv.lock\n")
    doc = write(repo / "prereg" / "preregistration.md", "# prereg\n")
    commit_all(repo, "freeze")
    msg = (
        f"x; sha256(MANIFEST-v1)={sha256_file(m1)}\n\n"
        f"sha256(prereg/preregistration.md)={sha256_file(doc)}\n"
    )
    git(repo, "tag", "-a", "prereg-v1", "-m", msg)

    m101 = write(repo / "prereg" / "MANIFEST-v1.0.1.sha256", "1" * 64 + "  uv.lock\n")
    commit_all(repo, "amendment 0")
    git(
        repo, "tag", "-a", "prereg-v1.0.1", "-m", f"a0; sha256(MANIFEST-v1.0.1)={sha256_file(m101)}"
    )

    git(repo, "checkout", "-q", "-b", "side")
    m102 = write(repo / "prereg" / "MANIFEST-v1.0.2.sha256", "2" * 64 + "  uv.lock\n")
    commit_all(repo, "side")
    git(repo, "tag", "-a", "prereg-v1.0.2", "-m", f"s; sha256(MANIFEST-v1.0.2)={sha256_file(m102)}")
    git(repo, "checkout", "-q", "main")
    git(repo, "tag", "prereg-v1.x-decoy")  # not a version tag: ignored
    return repo


def test_manifest_vs_tag_tmp_repo(tmp_path):
    repo = _tagged_repo(tmp_path)
    ctx = ctx_for(repo, verify_runner=FakeVerify(0))
    assert newest_prereg_tag(repo) == "prereg-v1.0.1"  # v1.0.2 is not merged into HEAD
    assert CHECKS["PF04"](ctx) == []
    # prereg-v1.0.1 carries no prereg line: PF04b falls back to the newest tag that does
    assert CHECKS["PF04b"](ctx) == []
    # verify is told about the amended manifest
    assert CHECKS["PF05"](ctx) == []
    argv, _ = ctx.verify_runner.calls[0]
    assert argv[-2:] == ["--manifest", "prereg/MANIFEST-v1.0.1.sha256"]

    write(repo / "prereg" / "MANIFEST-v1.0.1.sha256", "3" * 64 + "  uv.lock\n")
    (line,) = CHECKS["PF04"](ctx)
    assert "MANIFEST-v1.0.1" in line and "prereg-v1.0.1" in line
    write(repo / "prereg" / "preregistration.md", "# edited\n")
    (line,) = CHECKS["PF04b"](ctx)
    assert "preregistration.md" in line and "prereg-v1" in line

    git(repo, "merge", "-q", "--no-edit", "side")
    assert newest_prereg_tag(repo) == "prereg-v1.0.2"  # merged now


def test_version_order_is_numeric(tmp_path):
    repo = init_repo(tmp_path / "r")
    write(repo / "a.txt", "a\n")
    commit_all(repo)
    for t in ("prereg-v1", "prereg-v1.2", "prereg-v1.10", "prereg-v1.0.1", "prereg-v1.9"):
        git(repo, "tag", t)
    assert merged_prereg_tags(repo) == [
        "prereg-v1.10", "prereg-v1.9", "prereg-v1.2", "prereg-v1.0.1", "prereg-v1",
    ]  # fmt: skip
    msg = "sha256(MANIFEST-v1.2)=" + "a" * 64 + "\nsha256(MANIFEST-v1.10)=" + "b" * 64
    git(repo, "tag", "-a", "prereg-v1.11", "-m", msg)
    assert verify_manifest_arg(repo) == "prereg/MANIFEST-v1.10.sha256"  # not v1.2


def test_pf03_annotated_but_not_ancestor(tmp_path):
    """The real annotated tag (so it peels to TAG_COMMIT), fetched into a repo whose HEAD does
    not contain it: exactly the ancestry line."""
    repo = init_repo(tmp_path / "r")
    write(repo / "a.txt", "a\n")
    commit_all(repo)
    git(repo, "fetch", "-q", "--no-tags", str(REPO), "refs/tags/prereg-v1:refs/tags/prereg-v1")
    assert CHECKS["PF03"](ctx_for(repo)) == ["tag prereg-v1 is not an ancestor of HEAD"]
    assert merged_prereg_tags(repo) == []  # and PF04 then finds no tag merged into HEAD
    (line,) = CHECKS["PF04"](ctx_for(repo))
    assert "no prereg-v1 tag is merged into HEAD" in line


def test_pf03_tmp_repo(tmp_path):
    repo = init_repo(tmp_path / "r")
    write(repo / "a.txt", "a\n")
    commit_all(repo)
    (line,) = CHECKS["PF03"](ctx_for(repo))
    assert "not found" in line
    git(repo, "tag", "prereg-v1")  # lightweight
    lines = CHECKS["PF03"](ctx_for(repo))
    assert any("not annotated" in ln for ln in lines)
    assert any(pf.TAG_COMMIT in ln for ln in lines)  # peels to a different commit
    assert any("not annotated" in ln for ln in CHECKS["PF04"](ctx_for(repo)))


# --------------------------------------------------------------------------- PF01 / PF02 / PF07


def test_clean_scope(tmp_path):
    repo = init_repo(tmp_path / "r")
    write(repo / "src" / "a.py", "a = 1\n")
    write(repo / "results" / "x.csv", "a\n")
    write(repo / "configs" / "runs" / "a.yaml", "a: 1\n")
    commit_all(repo)
    ctx = ctx_for(repo)
    assert CHECKS["PF01"](ctx) == []

    write(repo / "results" / "x.csv", "a\n1\n")  # dirty results/ is fine (hash-checked instead)
    write(repo / "configs" / "runs" / "a.yaml", "a: 2\n")
    write(repo / "results" / "new.json", "{}\n")
    assert CHECKS["PF01"](ctx) == []

    write(repo / "src" / "x.py", "x = 1\n")  # untracked inside the scope
    (line,) = CHECKS["PF01"](ctx)
    assert "src/x.py" in line
    write(repo / "src" / "a.py", "a = 2\n")  # tracked, modified
    assert len(CHECKS["PF01"](ctx)) == 2


def test_clean_scope_ignored_and_hidden(tmp_path):
    """Files git status would not show: ignored inside the scope, or hidden by index flags."""
    repo = init_repo(tmp_path / "r")
    write(repo / ".gitignore", "runs/\n__pycache__/\n*.pt\n")  # the repo's own patterns
    write(repo / "src" / "a.py", "a = 1\n")
    write(repo / "src" / "b.py", "b = 1\n")
    commit_all(repo)
    ctx = ctx_for(repo)
    write(repo / "src" / "x" / "__pycache__" / "a.cpython-312.pyc", "bytecode")
    write(repo / "runs" / "p1-x" / "last.pt", "w")  # top-level runs/: outside the scope
    assert CHECKS["PF01"](ctx) == []

    write(repo / "src" / "x" / "runs" / "new.py", "evil = 1\n")  # unanchored `runs/` hides it
    (line,) = CHECKS["PF01"](ctx)
    assert "ignored" in line and "src/x/runs/" in line
    (repo / "src" / "x" / "runs" / "new.py").unlink()
    (repo / "src" / "x" / "runs").rmdir()
    assert CHECKS["PF01"](ctx) == []

    git(repo, "update-index", "--skip-worktree", "src/a.py")
    write(repo / "src" / "a.py", "a = 2\n")  # git status no longer shows this edit
    assert git(repo, "status", "--porcelain", "--", "src") == ""
    (line,) = CHECKS["PF01"](ctx)
    assert "skip-worktree" in line and "src/a.py" in line

    git(repo, "update-index", "--assume-unchanged", "src/b.py")
    write(repo / "src" / "b.py", "b = 2\n")
    lines = CHECKS["PF01"](ctx)
    assert len(lines) == 2 and any("assume-unchanged" in ln and "src/b.py" in ln for ln in lines)


def test_pf02_expected_commit(tmp_path):
    repo = init_repo(tmp_path / "r")
    write(repo / "a.txt", "a\n")
    head = commit_all(repo)
    assert CHECKS["PF02"](ctx_for(repo)) == []
    assert CHECKS["PF02"](ctx_for(repo, expected_commit=head)) == []
    (line,) = CHECKS["PF02"](ctx_for(repo, expected_commit="f" * 40))
    assert head in line and "f" * 40 in line


def test_pf07_run_config_vs_manifest(tmp_path):
    repo = init_repo(tmp_path / "r")
    cfg = write(repo / "configs" / "runs" / f"{RUN_ID}.yaml", "run: 1\n")
    write(repo / TEST_MANIFEST, f"{sha256_file(cfg)}  configs/runs/{RUN_ID}.yaml\n")
    commit_all(repo)
    ctx = ctx_for(repo, run_id=RUN_ID)
    assert CHECKS["PF07"](ctx_for(repo)) == []  # no run: nothing to check
    assert CHECKS["PF07"](ctx) == []
    assert CHECKS["PF07"](ctx_for(repo, run_id=RUN_ID, config_manifest=repo / TEST_MANIFEST)) == []

    write(cfg, "run: 2\n")  # configs/runs is outside PF01's scope: PF07 catches the edit
    (line,) = CHECKS["PF07"](ctx)
    assert RUN_ID in line
    write(cfg, "run: 1\n")

    (line,) = CHECKS["PF07"](ctx_for(repo, run_id="p1-forda-b2-jepa-s0"))
    assert "no entry" in line
    (line,) = CHECKS["PF07"](ctx_for(repo, run_id="../../etc/passwd"))
    assert "grammar" in line
    (line,) = CHECKS["PF07"](ctx_for(repo, run_id=RUN_ID + "\n"))  # `$` alone would accept it
    assert "grammar" in line

    # a manifest edited to match an edited config is refused: the manifest must be committed
    write(cfg, "run: 3\n")
    write(repo / TEST_MANIFEST, f"{sha256_file(cfg)}  configs/runs/{RUN_ID}.yaml\n")
    (line,) = CHECKS["PF07"](ctx)
    assert "uncommitted" in line
    untracked = write(
        repo / "configs" / "runs" / "MANIFEST-new.sha256",
        f"{sha256_file(cfg)}  configs/runs/{RUN_ID}.yaml\n",
    )
    (line,) = CHECKS["PF07"](ctx_for(repo, run_id=RUN_ID, config_manifest=untracked))
    assert "untracked" in line
    (line,) = CHECKS["PF07"](ctx_for(repo, run_id=RUN_ID, config_manifest=Path("nope.sha256")))
    assert "nope.sha256" in line


# --------------------------------------------------------------------------- PF07b (derived layer)

# R20: which kinds take a derived file, and a valid one for each that does
NEEDS_DERIVED = {
    "p2-forda-b1-jepa-s1": {"lr": 1e-3},  # P final
    "p2-forda-b1-sup-s0-lrB": {"compute_cap_gpu_s": 1200.5},  # S sweep (R3: cap_S itself)
    "p2-forda-b1-sup-s2": {"lr": 3e-4, "compute_cap_gpu_s": 1200.5},  # S final
}
# P1, P sweep, anchor, rand: none takes a derived file
VACUOUS = ("p1-forda-b1-jepa-s0", "p2-forda-b1-jepa-s0-lrA", "p6-cifar100-b1-jepa-s0",
           "p2-forda-b1-rand-s0")  # fmt: skip


def _record(rid: str, fields: dict, root: Path) -> Path:
    write_derived(rid, fields, written_by="test", inputs_sha256="0" * 64, root=root)
    return derived_path(rid, root)


def test_pf07b_per_kind(tmp_path):
    # C1 / D G-11: a train row whose kind takes a derived file (R20) needs it, holding exactly
    # those keys, with the sha256 its derived.csv row records; one line per failing run
    root = make_root(tmp_path / "root")
    copy_p1_config(root, VACUOUS[0])
    for rid in (*VACUOUS[1:], *NEEDS_DERIVED):
        grid_config(root, rid)
    for rid in VACUOUS:  # no derived file, and none needed
        assert pf.pf07b(rid, root=root) == [], rid
        assert CHECKS["PF07b"](ctx_for(root, run_id=rid)) == [], rid
    assert CHECKS["PF07b"](ctx_for(root)) == []  # no run: nothing to check
    for rid, fields in NEEDS_DERIVED.items():
        (line,) = pf.pf07b(rid, root=root)
        assert line.startswith("PREFLIGHT-FAIL PF07b ") and "missing" in line, line
        (detail,) = CHECKS["PF07b"](ctx_for(root, run_id=rid))
        assert line == f"PREFLIGHT-FAIL PF07b {detail}"
        path = _record(rid, fields, root)
        assert pf.pf07b(rid, root=root) == [], rid
        good = path.read_bytes()
        # same keys, other bytes: the derived.csv row no longer matches
        path.write_text(json.dumps({k: v * 2 for k, v in fields.items()}) + "\n", encoding="utf-8")
        (line,) = pf.pf07b(rid, root=root)
        assert line.startswith("PREFLIGHT-FAIL PF07b ") and "sha256" in line, line
        # a key outside required_derived (its sha recorded or not, the line is about the keys)
        extra = {**fields, "lr": 1e-3} if "lr" not in fields else {**fields, "heartbeat_s": 1.0}
        path.write_text(json.dumps(extra) + "\n", encoding="utf-8")
        (line,) = pf.pf07b(rid, root=root)
        assert line.startswith("PREFLIGHT-FAIL PF07b ") and "keys" in line, line
        path.write_bytes(good)
        assert pf.pf07b(rid, root=root) == []
    # a file with no derived.csv row, and a config PF07b cannot type, fail closed too
    table = derived_table(root).path
    table.write_text(table.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    (line,) = pf.pf07b("p2-forda-b1-jepa-s1", root=root)
    assert "derived.csv" in line
    for rid in ("p2-forda-b1-jepa-s2", "../../etc/passwd"):
        (line,) = pf.pf07b(rid, root=root)
        assert line.startswith("PREFLIGHT-FAIL PF07b "), line


def test_pf07b_swapped_cell_scratch_root(tmp_path, monkeypatch):
    # PF07b types the config with root's cells.csv: a G3-swapped cell (sc35 -> sc35b, RD-D5)
    # under a scratch --root passes _check, where the repo's default path would refuse it
    root = make_root(tmp_path / "root")
    swapped = [c.replace("sc35__", "sc35b__") for c in GRID_CELLS_PRE_G3]
    write_cells(root / "results" / "cells.csv", swapped)
    rid = "p4-sc35b-b1-jepa-s0"
    cfg_path = grid_config(root, rid)
    _record(rid, {"lr": 1e-3}, root)
    assert pf.pf07b(rid, root=root) == []
    monkeypatch.setattr(plan, "CELLS_CSV", tmp_path / "absent" / "cells.csv")
    with pytest.raises(ConfigError, match="run.cell_int"):
        read_run_config(cfg_path, root=root / "configs")
    assert pf.pf07b(rid, root=root) == []  # still: root's cells.csv, not the default


# --------------------------------------------------------------------------- PF08 / PF09 / PF10 / PF11


def test_pf08_disk(tmp_path):
    def disk(level):
        return lambda root: DiskState(level, 1, 2, f"detail-{level}")

    assert CHECKS["PF08"](ctx_for(tmp_path, disk_check=disk("ok"))) == []
    assert CHECKS["PF08"](ctx_for(tmp_path, disk_check=disk("warn"))) == []
    (line,) = CHECKS["PF08"](ctx_for(tmp_path, disk_check=disk("halt")))
    assert "detail-halt" in line


def test_ac_power(tmp_path):
    def run(supplies):
        root = tmp_path / f"ps{len(list(tmp_path.iterdir()))}"  # a fresh fake sysfs per case
        return CHECKS["PF09"](ctx_for(tmp_path, sysfs_power=make_sysfs(root, supplies)))

    assert run(THIS_LAPTOP) == []
    (line,) = run({**THIS_LAPTOP, "AC": ("Mains", "0")})  # USB-C online=1 does not count
    assert "AC online=0" in line
    (line,) = run({k: v for k, v in THIS_LAPTOP.items() if k != "AC"})
    assert "no Mains" in line
    (line,) = CHECKS["PF09"](ctx_for(tmp_path, sysfs_power=tmp_path / "absent"))
    assert "absent" in line


def test_gpu_idle(tmp_path):
    assert CHECKS["PF10"](ctx_for(tmp_path, nvidia_smi=FakeSmi(apps=""))) == []
    (line,) = CHECKS["PF10"](ctx_for(tmp_path, nvidia_smi=FakeSmi(apps="1234\n")))
    assert "1234" in line
    (line,) = CHECKS["PF10"](ctx_for(tmp_path, nvidia_smi=FakeSmi(rc=9)))
    assert "rc=9" in line

    def missing(argv, **kw):
        raise FileNotFoundError(2, "No such file or directory", "nvidia-smi")

    (line,) = CHECKS["PF10"](ctx_for(tmp_path, nvidia_smi=missing))
    assert "nvidia-smi" in line


def test_pf11_fingerprint(tmp_path):
    root = tmp_path / "r"
    write(root / "uv.lock", (REPO / "uv.lock").read_text(encoding="utf-8"))
    ctx = ctx_for(root, nvidia_smi=FakeSmi())
    assert CHECKS["PF11"](ctx) == ["no baseline: run tools/env_baseline.py"]

    fields = fingerprint_fields(root, nvidia=lambda f: nvidia_query(f, runner=FakeSmi()))
    record_baseline(root / env.BASELINE_REL, fields)
    assert CHECKS["PF11"](ctx) == []
    (line,) = CHECKS["PF11"](ctx_for(root, nvidia_smi=FakeSmi(driver="595.112.08")))
    assert "driver" in line and env_fingerprint(fields) in line

    def no_gpu(argv, **kw):
        return subprocess.CompletedProcess(argv, 6, "", "No devices were found\n")

    (line,) = CHECKS["PF11"](ctx_for(root, nvidia_smi=no_gpu))
    assert "nvidia-smi" in line and "No devices were found" in line

    write(root / env.BASELINE_REL, "{not json\n")
    (line,) = CHECKS["PF11"](ctx)
    assert "baseline" in line


# --------------------------------------------------------------------------- the whole preflight


@pytest.fixture
def clone(tmp_path):
    """A clean clone of this checkout's HEAD less its ``results/``: the real tag, manifest,
    prereg and uv.lock, with ``.venv`` linked to the running interpreter's prefix (PF06), the
    committed P1 run config and a test manifest of it (PF07; PF07b types the config, so it is the
    real one), and a baseline recorded with the fake GPU (PF11).

    ``results/`` is the study's per-run state (P1's baseline, the smoke records, G3's
    ``cells.csv``), so it is never checked out: ``record_baseline`` refuses to replace a
    baseline, and the real one fingerprints the laptop, not the fake GPU. A P1 run's preflight
    reads nothing else there (PF07b is vacuous for P1). The fixture's commit drops it from the
    tree, so the clone is clean."""
    dst = tmp_path / "repo"
    head = git(REPO, "rev-parse", "HEAD").strip()
    subprocess.run(
        ["git", "clone", "-q", "--shared", "--no-checkout", str(REPO), str(dst)],
        env=GIT_ENV, check=True, capture_output=True,
    )  # fmt: skip
    git(dst, "update-ref", "--no-deref", "HEAD", head)  # detached at HEAD, nothing checked out
    git(dst, "restore", "--source=HEAD", "--staged", "--worktree", "--", ".", ":(exclude)results")
    (dst / ".venv").symlink_to(Path(sys.prefix).resolve(), target_is_directory=True)
    cfg = dst / "configs" / "runs" / f"{RUN_ID}.yaml"  # committed (MANIFEST-p1)
    write(dst / TEST_MANIFEST, f"{sha256_file(cfg)}  configs/runs/{RUN_ID}.yaml\n")
    # -f: the repo's unanchored `runs/` ignore rule also matches configs/runs/ (see report)
    git(dst, "add", "-f", str(cfg), str(dst / TEST_MANIFEST))
    git(dst, "commit", "-q", "-m", "test run config, without the study's results/")
    # nothing left staged or modified (the `.venv` symlink is untracked: `.venv/` is dirs only)
    assert not (dst / "results").exists()
    assert git(dst, "status", "--porcelain", "--untracked-files=no") == ""
    fields = fingerprint_fields(dst, nvidia=lambda f: nvidia_query(f, runner=FakeSmi()))
    record_baseline(dst / env.BASELINE_REL, fields)
    return dst


def full_ctx(root: Path, tmp: Path, **kw) -> PreflightContext:
    base = {
        "repo_root": root,
        "run_id": RUN_ID,
        "expected_commit": git(root, "rev-parse", "HEAD").strip(),
        "config_manifest": TEST_MANIFEST,
        "sysfs_power": make_sysfs(tmp / "ps-ok", THIS_LAPTOP),
        "nvidia_smi": FakeSmi(),
        "verify_runner": FakeVerify(0),
        "disk_check": lambda r: DiskState("ok", 450 * 10**9, 11 * 10**9, "ok"),
    }
    return PreflightContext(**{**base, **kw})


def test_preflight_reports_every_failure(clone, tmp_path):
    ok = full_ctx(clone, tmp_path)
    assert pf.preflight(ok) == []
    assert ok.verify_runner.calls and ok.nvidia_smi.calls  # PF05, PF10 and PF11 really ran

    bad = full_ctx(
        clone,
        tmp_path,
        verify_runner=FakeVerify(1, "MISMATCH uv.lock\n"),
        sysfs_power=make_sysfs(tmp_path / "ps-bad", {**THIS_LAPTOP, "AC": ("Mains", "0")}),
        nvidia_smi=FakeSmi(apps="1234\n"),
    )
    lines = pf.preflight(bad)
    assert len(lines) == 3, lines
    assert [ln.split()[:2] for ln in lines] == [
        ["PREFLIGHT-FAIL", "PF05"],
        ["PREFLIGHT-FAIL", "PF09"],
        ["PREFLIGHT-FAIL", "PF10"],
    ]
    assert lines[0] == "PREFLIGHT-FAIL PF05 MISMATCH uv.lock"


def test_verify_runs_after_everything_it_could_touch(clone, tmp_path):
    """PF05 launches `uv`; the fingerprint (PF11) and the package check (PF06) are read first."""
    smi = FakeSmi()
    seen_at_verify = []

    class OrderedVerify(FakeVerify):
        def __call__(self, argv, **kw):
            seen_at_verify.extend(a[1] for a, _ in smi.calls)
            return super().__call__(argv, **kw)

    ctx = full_ctx(clone, tmp_path, nvidia_smi=smi, verify_runner=OrderedVerify(0))
    assert pf.preflight(ctx) == []
    assert "--query-gpu=name,driver_version" in seen_at_verify  # PF11's fields were read already
    order = pf.EVAL_ORDER
    assert order[-1] == "PF05" and set(order) == set(CHECKS)
    assert order.index("PF06") < order.index("PF05") and order.index("PF10") < order.index("PF11")


def test_check_ids_in_spec_order():
    assert list(CHECKS) == [
        "PF01", "PF02", "PF03", "PF04", "PF04b", "PF05", "PF06", "PF07", "PF07b", "PF08", "PF09",
        "PF10", "PF11",
    ]  # fmt: skip
    assert pf.TAG == "prereg-v1" and pf.TAG_COMMIT == "8051120b2a9126be18909a6e428120b18c9b2bf3"
    assert pf.CLEAN_SCOPE == (
        "src", "tools", "tests", "configs/base.yaml", "configs/datasets", "configs/backbones",
        "configs/arms", "configs/mu", "configs/queues", "pyproject.toml", "uv.lock",
        ".python-version", "Makefile", "prereg",
    )  # fmt: skip
