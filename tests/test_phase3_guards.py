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


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _imported_names(
    source: str, module: str, is_package: bool, *, type_checking: bool = True
) -> set[tuple[str, int]]:
    """``{(absolute name, line)}`` of every static import (inside functions too).

    ``from p import n`` yields both ``p`` and ``p.n``: the caller keeps what resolves to a file.
    Relative imports are resolved against ``module``. ``type_checking=False`` leaves out the
    body of an ``if TYPE_CHECKING:`` block, which never runs.
    """
    package = module if is_package else module.rpartition(".")[0]
    tree = ast.parse(source)
    skip: set[int] = set()
    if not type_checking:
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                skip.update(id(n) for stmt in node.body for n in ast.walk(stmt))
    names: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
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


# --------------------------------------------------------------------------- the run path (Task 22)

ANALYSIS = "jepa_mu.analysis"
RESULTS_IO = "jepa_mu.analysis.results_io"
# The run path (queue, run, budget, throughput) imports only analysis.results_io. runner.grid is
# the offline config generator (tools/gen_configs.py at G3), never on the queue or run path: it
# also reads the G3 record and the frozen readings.
GRID = "jepa_mu.runner.grid"
NOT_UNDER_RESULTS_IO = ("jepa_mu.runner.queue", "jepa_mu.runner.run", GRID, "jepa_mu.mu")


def _module_of(name: str) -> str:
    """The module an imported name lives in: its longest dotted prefix that is a file."""
    parts = name.split(".")
    while parts and _module_file(".".join(parts)) is None:
        parts.pop()
    return ".".join(parts)


def test_runner_imports_only_results_io_from_analysis():
    """Rule (a): every ``jepa_mu.runner`` module but ``runner.grid`` imports, from the analysis
    package, ``analysis.results_io`` and nothing else, at module level or inside a function.

    The rule is literal: it reads the runner modules' own imports. The run child's transitive
    closure is wider (review M3): through ``eval.stage`` (``analysis.p1.read_snapshots``) and
    ``eval.retrieval_audit`` (``analysis.frozen.AID``, ``analysis.stats.analysis_rng``) it holds
    ``analysis.frozen``, ``analysis.stats`` and ``analysis.p1`` too. That is harmless: they are
    the thresholds and readings registry, the numeric helpers and the P1 readers, and none of
    them reaches the grid generator, G3 or μ beyond what Phase 2 already had.
    ``test_run_path_never_reaches_runner_grid`` pins that on the closure itself."""
    files = {_module_name(p): p for p in sorted((PACKAGE_DIR / "runner").rglob("*.py"))}
    assert {"jepa_mu.runner.queue", "jepa_mu.runner.run", GRID} <= set(files)
    offenders, grid_reads = {}, set()
    for module, p in files.items():
        names = _imported_names(p.read_text(encoding="utf-8"), module, p.name == "__init__.py")
        got = {_module_of(n) for n, _ in names if n == ANALYSIS or n.startswith(ANALYSIS + ".")}
        extra = got - {ANALYSIS, RESULTS_IO}
        if module == GRID:
            grid_reads = extra
        elif extra:
            offenders[p.relative_to(REPO).as_posix()] = sorted(extra)
    assert not offenders, f"runner modules import analysis beyond results_io: {offenders}"
    assert grid_reads, (
        "runner.grid no longer imports analysis beyond results_io: drop its exemption"
    )


def test_results_io_closure_stays_off_the_run_path():
    """Rule (b): the static import closure of ``analysis.results_io`` (every import, function-level
    ones too, followed transitively with each module's parent packages) holds no
    ``runner.queue``, ``runner.run``, ``runner.grid`` or ``jepa_mu.mu`` module. So the queue's
    import of it can never close a cycle, nor pull the trainer or μ into the queue process.
    Only ``if TYPE_CHECKING:`` bodies are left out: they never run (results_io names
    ``runner.resolve.RunConfig`` there, for its annotations)."""
    seen = _closure(RESULTS_IO)
    assert {RESULTS_IO, "jepa_mu.runner.plan"} <= seen
    bad = sorted(
        m for m in seen if any(m == f or m.startswith(f + ".") for f in NOT_UNDER_RESULTS_IO)
    )
    assert not bad, f"analysis.results_io reaches the run path: {bad}"


OFFLINE_ONLY = (  # the G3 and generator modules: never on the run path (review M3)
    "jepa_mu.analysis.g3",
    "jepa_mu.analysis.g3_cost",
    GRID,
    "jepa_mu.runner.genset",
)
# What the run path does reach of the analysis package (rule (a)'s docstring says why)
RUN_PATH_ANALYSIS = {
    ANALYSIS,
    RESULTS_IO,
    "jepa_mu.analysis.frozen",
    "jepa_mu.analysis.stats",
    "jepa_mu.analysis.p1",
}


def test_run_path_never_reaches_runner_grid():
    """Rule (a)'s exemption stays offline: ``runner.grid`` imports ``analysis.g3``, which imports
    ``runner.queue``, so the queue, the run child or the evaluation stage importing ``grid``
    (even lazily) would make the generator part of the run path. Same static closure as rule (b).
    None of them reaches the G3 or generator modules, and of the analysis package they reach
    only the modules rule (a)'s docstring names (review M3)."""
    for start in ("jepa_mu.runner.queue", "jepa_mu.runner.run", "jepa_mu.eval.stage"):
        seen = _closure(start)
        assert not seen & set(OFFLINE_ONLY), f"{start} reaches {sorted(seen & set(OFFLINE_ONLY))}"
        analysis = {m for m in seen if m == ANALYSIS or m.startswith(ANALYSIS + ".")}
        assert analysis <= RUN_PATH_ANALYSIS, (
            f"{start} reaches {sorted(analysis - RUN_PATH_ANALYSIS)}"
        )


def _closure(start: str) -> set[str]:
    """The static import closure of ``start``: every ``jepa_mu`` import, function-level ones too,
    followed transitively with each module's parent packages; ``if TYPE_CHECKING:`` bodies are
    left out, since they never run."""
    seen: set[str] = set()
    todo = [start]
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        parts = module.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]  # import runs each __init__
        p = _module_file(module)
        names = _imported_names(
            p.read_text(encoding="utf-8"), module, p.name == "__init__.py", type_checking=False
        )
        todo += [_module_of(n) for n, _ in names if n.startswith("jepa_mu.") and _module_of(n)]
    return seen


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if TYPE_CHECKING:\n    import jepa_mu.runner.queue\n", set()),
        ("if typing.TYPE_CHECKING:\n    pass\nelse:\n    import jepa_mu.runner.run\n", {"run"}),
        ("def f():\n    from jepa_mu.runner import queue\n", {"queue"}),
        ("try:\n    import jepa_mu.runner.run\nexcept ImportError:\n    pass\n", {"run"}),
    ],
)
def test_closure_detector_skips_only_type_checking(source, expected):
    names = _imported_names(source, "jepa_mu.analysis.x", False, type_checking=False)
    assert {_module_of(n) for n, _ in names} - {"jepa_mu.runner"} == {
        f"jepa_mu.runner.{m}" for m in expected
    }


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


# The name rule above allowlists the loader's name only; a direct ``registry.load_arrays(slug,
# "test", root)`` would pass it (review M2). So every ``load_arrays`` call whose split is the
# constant "test" is flagged too, outside ``train/data.py``, where ``load_eval_split`` makes it.
TEST_SPLIT_LOADERS = frozenset({"train/data.py"})


def _constant_test_loads(source: str) -> list[int]:
    """Lines of every call to a callee named ``load_arrays`` (a bare name or an attribute) whose
    split, the second positional argument or ``split=``, is the constant ``"test"``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        callee = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if callee != "load_arrays":
            continue
        split = node.args[1] if len(node.args) > 1 else None
        split = next((k.value for k in node.keywords if k.arg == "split"), split)
        if isinstance(split, ast.Constant) and split.value == "test":
            lines.append(node.lineno)
    return sorted(lines)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("registry.load_arrays(slug, 'test', root)", [1]),
        ("load_arrays(slug, split='test', data_root=root)", [1]),
        ("x = 1\nregistry.load_arrays(slug, 'val', root)", []),
        ("registry.load_arrays(slug, split, root)", []),  # a variable: the name rule's business
        ("load_train(slug, 'test', root)", []),
    ],
)
def test_constant_test_load_detector(source, expected):
    assert _constant_test_loads(source) == expected


def test_only_load_eval_split_loads_the_test_split_directly():
    files = sorted(PACKAGE_DIR.rglob("*.py"))
    offenders, loaders = {}, set()
    for p in files:
        hits = _constant_test_loads(p.read_text(encoding="utf-8"))
        name = p.relative_to(PACKAGE_DIR).as_posix()
        if hits and name in TEST_SPLIT_LOADERS:
            loaders.add(name)
        elif hits:
            offenders[p.relative_to(REPO).as_posix()] = hits
    assert not offenders, f"load_arrays(..., 'test', ...) outside load_eval_split: {offenders}"
    assert loaders == TEST_SPLIT_LOADERS, "train/data.py no longer loads it: prune the list"


# --------------------------------------------------------------------------- RD-C6's bit (X12)

EXPECTED_ROWS_CALLERS = {  # every reader of a run's expected rows (Minor 1)
    "analysis/gate_blocks.py",
    "analysis/scorecard.py",
    "eval/rows.py",
    "eval/stage.py",
    "runner/queue.py",
}


def _expected_rows_calls(source: str) -> list[tuple[int, bool]]:
    """(line, passes ``attentive=``) of every call whose callee is named ``expected_rows``."""
    calls = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name == "expected_rows":
            calls.append((node.lineno, any(k.arg == "attentive" for k in node.keywords)))
    return calls


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("expected_rows(r, kind=k, hfix=h, attentive=cfg.attentive)", [(1, True)]),
        ("rio.expected_rows(r, kind=k, hfix=h)", [(1, False)]),
        ("results_io.expected_rows(\n  r,\n  attentive=a,\n)", [(1, True)]),
        ("def expected_rows(run_id, *, attentive=True):\n    pass", []),
        ("f = expected_rows", []),
    ],
)
def test_expected_rows_call_detector(source, expected):
    assert _expected_rows_calls(source) == expected


def test_every_expected_rows_call_passes_the_attentive_bit():
    # RD-C6: ladder item 2's bit lives in the config, and every reader of a run's expected rows
    # must pass it; a call that relied on the default would count a re-emitted P seed-0 final's
    # 12 attentive slots missing (a queue that re-evaluates it forever, a gate that never passes)
    offenders, callers = {}, set()
    for p in sorted(PACKAGE_DIR.rglob("*.py")):
        name = p.relative_to(PACKAGE_DIR).as_posix()
        calls = _expected_rows_calls(p.read_text(encoding="utf-8"))
        if calls:
            callers.add(name)
        if bad := [line for line, ok in calls if not ok]:
            offenders[name] = bad
    assert not offenders, f"expected_rows called without attentive=: {offenders}"
    assert callers == EXPECTED_ROWS_CALLERS, "the callers changed: review them, then the list"
