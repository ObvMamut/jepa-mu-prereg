"""Phase-2 guards on the gate-1 freeze (plan Task 1; Global Constraints "Never edit" / "Never import").

1. ``test_prep_versions_unchanged``: no dataset prep module or registry helper module was
   edited. Such an edit changes ``prep_version``, so the committed manifests would stop matching.
2. ``test_hash_only_passes``: the frozen set, ``uv.lock``, the manifests and the filed μ outputs
   still match ``prereg/MANIFEST-v1.sha256``. This is the same subprocess every training preflight
   runs.
3. ``test_no_phase2_imports_predict``: Phase-2 code never imports ``jepa_mu.mu.predict``, whose
   first statements pin the BLAS/OpenMP threads for the whole process (06:216).

The checks run as ``python -I`` subprocesses because the pytest process is not clean. Other
tests swap the dataset registry out, and ``tests/mu`` imports ``predict``, which has already set
``OMP_NUM_THREADS`` in this process.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "jepa_mu"
PHASE2_PACKAGES = ("train", "mediators", "eval", "runner", "monitor", "analysis")
PHASE2_UTILS = ("seeding", "log", "store")
THREAD_PINS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
PREDICT = "jepa_mu.mu.predict"
# verify imports predict at call time (check_rerun, main without --hash-only), so Phase-2 code
# may only run it as a subprocess (plan Global Constraints): an in-process import is forbidden too.
VERIFY = "jepa_mu.mu.verify"
FORBIDDEN = (PREDICT, VERIFY)


def _python_I(code: str, *args: str, env: dict[str, str] | None = None):
    return subprocess.run(
        [sys.executable, "-I", "-c", code, *args],
        cwd=REPO,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )


# --------------------------------------------------------------------------- prep_version

_PREP_VERSIONS = """
import importlib, json
from jepa_mu.data import registry
for name in registry.ENTRY_MODULES:
    importlib.import_module(name)
print(json.dumps({s: registry.prep_version(e) for s, e in sorted(registry.REGISTRY.items())}))
"""


def test_prep_versions_unchanged():
    manifests = sorted((REPO / "data" / "manifests").glob("*.json"))
    assert len(manifests) == 20
    r = _python_I(_PREP_VERSIONS)
    assert r.returncode == 0, r.stderr
    computed = json.loads(r.stdout)
    committed = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))["prep_version"] for p in manifests
    }
    unregistered = sorted(set(committed) - set(computed))
    assert not unregistered, f"manifests with no registry entry: {unregistered}"
    changed = {s: (committed[s], computed[s]) for s in committed if computed[s] != committed[s]}
    assert not changed, f"prep_version (committed, now) differs: {changed}"


# --------------------------------------------------------------------------- freeze manifest


def test_hash_only_passes():
    # --no-sync: a check must never repair the venv it checks (uv run syncs by default).
    cmd = [
        "env", "-i", f"HOME={os.environ['HOME']}", f"PATH={os.environ['PATH']}",
        "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
        "uv", "run", "--frozen", "--offline", "--no-sync", "python", "-I", "-m",
        "jepa_mu.mu.verify", "--hash-only",
    ]  # fmt: skip
    r = subprocess.run(cmd, cwd=REPO, check=False, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


# --------------------------------------------------------------------------- no predict import


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _predict_imports(source: str, module: str, is_package: bool = False) -> list[int]:
    """Line numbers in ``source`` of every static import of ``jepa_mu.mu.predict`` or
    ``jepa_mu.mu.verify`` (absolute or relative, at any depth, inside functions too), and of
    every ``import_module`` / ``__import__`` call naming either module by literal."""
    package = module if is_package else module.rpartition(".")[0]
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            # importlib.import_module("...") / __import__("..."); a subprocess argv naming
            # ``-m jepa_mu.mu.verify`` is the sanctioned path and is not a call to these.
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            arg = node.args[0] if node.args else None
            name = str(arg.value) if isinstance(arg, ast.Constant) else ""
            if fname in ("import_module", "__import__") and any(
                name == m or name.startswith(m + ".") for m in FORBIDDEN
            ):
                hits.append(node.lineno)
            continue
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                parent = ".".join(base + ([node.module] if node.module else []))
            else:
                parent = node.module or ""
            names = [parent] + [f"{parent}.{a.name}" for a in node.names]
        else:
            continue
        if any(n == m or n.startswith(m + ".") for n in names for m in FORBIDDEN):
            hits.append(node.lineno)
    return hits


@pytest.mark.parametrize(
    "source",
    [
        "import jepa_mu.mu.predict",
        "import jepa_mu.mu.predict as p",
        "from jepa_mu.mu import predict",
        "from jepa_mu.mu import aggregate, predict",
        "from jepa_mu.mu.predict import run",
        "from ..mu import predict",
        "from ..mu.predict import run",
        "def f():\n    from jepa_mu.mu import predict\n",
        "import jepa_mu.mu.verify",
        "from jepa_mu.mu import verify",
        "from jepa_mu.mu.verify import main",
        "import importlib\nimportlib.import_module('jepa_mu.mu.predict')",
        "importlib.import_module('jepa_mu.mu.verify')",
    ],
)
def test_predict_import_detector_catches(source):
    assert _predict_imports(source, "jepa_mu.runner.run") != []


@pytest.mark.parametrize(
    "source",
    [
        "from jepa_mu.mu import aggregate",
        "from jepa_mu.mu import predictor_side",
        "import jepa_mu.mu.predictor_side",
        "from . import predictor",
        "x = 'jepa_mu.mu.predict'",
        "cmd = ['uv', 'run', 'python', '-I', '-m', 'jepa_mu.mu.verify', '--hash-only']",
        "importlib.import_module('jepa_mu.mu.predictor_side')",
    ],
)
def test_predict_import_detector_ignores(source):
    assert _predict_imports(source, "jepa_mu.runner.run") == []


_IMPORT_ALL = """
import importlib, json, os, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps({"predict": "jepa_mu.mu.predict" in sys.modules,
                  "pins": sorted(k for k in os.environ if k in %r)}))
"""


def test_no_phase2_imports_predict():
    files = sorted(p for p in SRC.rglob("*.py") if not p.is_relative_to(SRC / "mu"))
    assert SRC / "runner" / "plan.py" in files and SRC / "utils" / "seeding.py" in files
    offenders = {}
    for p in files:
        source = p.read_text(encoding="utf-8")
        if lines := _predict_imports(source, _module_name(p), p.name == "__init__.py"):
            offenders[str(p.relative_to(REPO))] = lines
    assert not offenders, f"Phase-2 code imports {PREDICT}: {offenders}"

    modules = [
        _module_name(p)
        for pkg in PHASE2_PACKAGES
        if (SRC / pkg).is_dir()
        for p in sorted((SRC / pkg).rglob("*.py"))
    ]
    modules += [f"jepa_mu.utils.{m}" for m in PHASE2_UTILS if (SRC / "utils" / f"{m}.py").is_file()]
    assert "jepa_mu.runner.plan" in modules and "jepa_mu.utils.seeding" in modules
    env = {k: v for k, v in os.environ.items() if k not in THREAD_PINS}
    r = _python_I(_IMPORT_ALL % (THREAD_PINS,), *modules, env=env)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"predict": False, "pins": []}


def test_cpu_optimizer_step_does_not_init_cuda():
    # torch's optimizer health check calls torch.accelerator.current_stream(), which creates a
    # CUDA context whenever a GPU is visible; tests/conftest.py hides the GPU from the suite.
    p = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([p], lr=1e-3)
    p.sum().backward()
    opt.step()
    assert not torch.cuda.is_initialized()
