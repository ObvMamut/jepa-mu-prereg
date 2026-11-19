"""Phase-3 guards (plan Task 1; rulings X0.4, X0.5).

Four checks that stay valid as Phase-3 modules land, because each one walks a glob and names no
file that does not exist yet:

1. ``test_p1_manifest_checks``: no P1 config changed a byte (X0.4).
2. ``test_frozen_set_imports_no_phase3_module``: nothing the frozen set imports lives in a Phase-2
   or Phase-3 package (X0.5). The frozen set is itself defined by import closure
   (``mu.verify.frozen_paths``), so a frozen file importing a new module would silently *grow*
   the set; this test checks the closure against the package names instead of trusting it.
3. ``test_analysis_imports_nothing_from_mu``: μ reaches the analysis through
   ``prereg/predictions-v1.csv`` only (digest B R2).
4. ``test_phase3_tools_never_import_predict``: ``tools/*.py`` never imports ``mu.predict`` or
   ``mu.verify``. ``test_no_phase2_imports_predict`` walks ``src/`` only.

The existing ``test_no_phase2_imports_predict`` and ``test_hash_only_passes`` already walk the
packages, so every new module is covered by them; they are not duplicated here.
"""

import ast
import subprocess
from pathlib import Path

import pytest

from jepa_mu.data.registry import HELPER_MODULES
from jepa_mu.mu.verify import frozen_paths

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PACKAGE_DIR = SRC / "jepa_mu"
# Everything built in Phase 2 or Phase 3 sits in one of these packages (the frozen set is ``mu``
# plus the ``data``, ``models`` and ``utils`` modules it imports).
NON_FROZEN_PACKAGES = ("train", "mediators", "eval", "runner", "monitor", "analysis")
FORBIDDEN_MU = ("jepa_mu.mu.predict", "jepa_mu.mu.verify")


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_names(source: str, module: str, is_package: bool) -> set[tuple[str, int]]:
    """``{(absolute name, line)}`` of every static import (inside functions too).

    ``from p import n`` yields both ``p`` and ``p.n``: the caller keeps what resolves to a file.
    Relative imports are resolved against ``module``.
    """
    package = module if is_package else module.rpartition(".")[0]
    names: set[tuple[str, int]] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update((a.name, node.lineno) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                parent = ".".join(base + ([node.module] if node.module else []))
            else:
                parent = node.module or ""
            names.add((parent, node.lineno))
            names.update((f"{parent}.{a.name}", node.lineno) for a in node.names)
    return names


def _module_file(name: str) -> Path | None:
    base = SRC.joinpath(*name.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.is_file():
            return p
    return None


def _hits(source: str, module: str, is_package: bool, forbidden: tuple[str, ...]) -> list[int]:
    return sorted(
        {
            line
            for name, line in _imported_names(source, module, is_package)
            if any(name == f or name.startswith(f + ".") for f in forbidden)
        }
    )


# --------------------------------------------------------------------------- X0.4


def test_p1_manifest_checks():
    r = subprocess.run(
        ["sha256sum", "-c", "configs/runs/MANIFEST-p1.sha256"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, f"stdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-2000:]}"


# --------------------------------------------------------------------------- X0.5


def test_frozen_set_imports_no_phase3_module():
    frozen = {p.resolve() for p in frozen_paths(REPO)}
    py = sorted(p for p in frozen if p.suffix == ".py")
    assert py, "frozen_paths() lists no .py file"

    in_new_package = [
        p.relative_to(REPO).as_posix()
        for p in py
        if p.is_relative_to(PACKAGE_DIR)
        and p.relative_to(PACKAGE_DIR).parts[0] in NON_FROZEN_PACKAGES
    ]
    assert not in_new_package, f"the frozen set contains Phase-2/3 modules: {in_new_package}"

    offenders: dict[str, list[str]] = {}
    for p in py:
        source = p.read_text(encoding="utf-8")
        for name, _line in sorted(
            _imported_names(source, _module_name(p), p.name == "__init__.py")
        ):
            if name != "jepa_mu" and not name.startswith("jepa_mu."):
                continue
            target = _module_file(name)
            if target is None:  # ``from m import attribute``: no file of its own
                continue
            if target.resolve() in frozen or name in HELPER_MODULES or target.name == "__init__.py":
                continue
            offenders.setdefault(p.relative_to(REPO).as_posix(), []).append(name)
    assert not offenders, f"frozen files import outside frozen/helper/__init__: {offenders}"


def test_analysis_imports_nothing_from_mu():
    files = sorted((PACKAGE_DIR / "analysis").rglob("*.py"))
    assert files, "no analysis module found"
    offenders = {}
    for p in files:
        hits = _hits(
            p.read_text("utf-8"), _module_name(p), p.name == "__init__.py", ("jepa_mu.mu",)
        )
        if hits:
            offenders[p.relative_to(REPO).as_posix()] = hits
    assert not offenders, f"analysis imports jepa_mu.mu.*: {offenders}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import jepa_mu.mu.predict", [1]),
        ("from jepa_mu.mu import verify", [1]),
        ("from jepa_mu.mu.verify import main", [1]),
        ("def f():\n    from jepa_mu.mu import predict\n", [2]),
        ("from jepa_mu.mu import aggregate", []),
        ("import jepa_mu.mu.predictor_side", []),
        ("cmd = ['-m', 'jepa_mu.mu.verify']", []),
    ],
)
def test_forbidden_import_detector(source, expected):
    # Static imports only: ``importlib.import_module("jepa_mu.mu.predict")`` is out of scope here
    # (test_phase2_guards' detector covers it for ``src/``; ``tools/`` has no such call).
    assert _hits(source, "tools.x", False, FORBIDDEN_MU) == expected


@pytest.mark.parametrize(
    ("source", "module", "is_package", "expected"),
    [
        ("from ..mu import predict", "jepa_mu.analysis.stats", False, [1]),
        ("from ..mu.predict import run", "jepa_mu.analysis.stats", False, [1]),
        ("from ...mu import verify", "jepa_mu.analysis.sub.stats", False, [1]),
        ("from .. import mu", "jepa_mu.analysis.stats", False, []),
        ("from ..mu import aggregate", "jepa_mu.analysis.stats", False, []),
        ("from .predict import run", "jepa_mu.mu.other", False, [1]),
        ("from . import predict", "jepa_mu.mu", True, [1]),
        ("from . import predictor", "jepa_mu.analysis", True, []),
    ],
)
def test_forbidden_import_detector_resolves_relative_imports(source, module, is_package, expected):
    assert _hits(source, module, is_package, FORBIDDEN_MU) == expected


def test_phase3_tools_never_import_predict():
    # A glob, not a list: a tool added by a later task is covered the day it lands.
    files = sorted((REPO / "tools").glob("*.py"))
    assert files, "no tool found under tools/"
    offenders = {}
    for p in files:
        hits = _hits(p.read_text(encoding="utf-8"), f"tools.{p.stem}", False, FORBIDDEN_MU)
        if hits:
            offenders[p.name] = hits
    assert not offenders, f"tools import mu.predict / mu.verify in-process: {offenders}"


# --------------------------------------------------------------------------- R15 (test split)

TEST_SPLIT_READER = "load_eval_split"
# R15: the test split is touched once, by the evaluation stage. An allowlist of the modules that
# may name the loader, checked over every module of the package, so a new module that reads the
# test split fails here the day it lands. ``train/data.py`` defines the loader (a definition is
# not a reference, so it is walked like the rest); ``eval/stage.py`` is the evaluation stage.
TEST_SPLIT_READERS = frozenset({"eval/stage.py"})


def _references(source: str, name: str) -> list[int]:
    """Lines that import or reference ``name``: an import alias, a bare name, an attribute, or a
    string equal to it (``getattr(m, "name")``). Function definitions and docstrings do not count."""
    lines = set()
    for node in ast.walk(ast.parse(source)):
        names = ()
        if isinstance(node, ast.alias):
            names = (node.name.split(".")[-1], node.asname)
        elif isinstance(node, ast.Name):
            names = (node.id,)
        elif isinstance(node, ast.Attribute):
            names = (node.attr,)
        elif isinstance(node, ast.Constant):
            names = (node.value,)
        if name in names:
            lines.add(node.lineno)
    return sorted(lines)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from jepa_mu.train.data import load_eval_split", [1]),
        ("from jepa_mu.train.data import load_eval_split as f", [1]),
        ("from jepa_mu.train import data\ndata.load_eval_split(c, r)", [2]),
        ("x = load_eval_split", [1]),
        ("getattr(m, 'load_eval_split')", [1]),
        ("def load_eval_split(cfg):\n    '''The load_eval_split doc.'''\n", []),
        ("from jepa_mu.train.data import load_train_data", []),
    ],
)
def test_test_split_reference_detector(source, expected):
    assert _references(source, TEST_SPLIT_READER) == expected


def test_only_the_evaluation_stage_reads_the_test_split():
    files = sorted(PACKAGE_DIR.rglob("*.py"))
    rel = {p.relative_to(PACKAGE_DIR).as_posix() for p in files}
    assert TEST_SPLIT_READERS <= rel, f"an allowed reader is missing: {TEST_SPLIT_READERS - rel}"
    assert {"train/data.py", "runner/run.py", "mediators/snapshots.py"} <= rel
    offenders, readers = {}, set()
    for p in files:
        hits = _references(p.read_text(encoding="utf-8"), TEST_SPLIT_READER)
        name = p.relative_to(PACKAGE_DIR).as_posix()
        if hits and name in TEST_SPLIT_READERS:
            readers.add(name)
        elif hits:
            offenders[p.relative_to(REPO).as_posix()] = hits
    assert not offenders, f"the test split is read outside the evaluation stage: {offenders}"
    assert readers == TEST_SPLIT_READERS, "an allowlisted reader no longer reads it: prune the list"
