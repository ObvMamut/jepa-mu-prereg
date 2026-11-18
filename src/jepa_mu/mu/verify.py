"""Re-run the μ pipeline bitwise and check the freeze manifest [FROZEN, gate 1].

    python -I -m jepa_mu.mu.verify                 # full: manifest + filed outputs + bitwise re-run
    python -I -m jepa_mu.mu.verify --hash-only     # only prereg/MANIFEST-v1.sha256 (Phase 2 preflight)

Exit 0 when everything matches, 1 otherwise, with one line per mismatch on stdout:

    MISMATCH <path>        a file's sha256 differs from the manifest that lists it
    MISSING <path>         a listed file does not exist (or the manifest itself is missing)
    UNLISTED <path>        a file that must be covered is not listed (frozen set, output dir)
    RERUN-DIFFERS <path>   a fresh run of predict produced different bytes for this output

Spec: 05 §4.3 (the freeze is "check them yourself"), 06 §6.1 (bitwise μ pipeline), 07 §7
(outputs), plan Tasks 13-15, and the controller ruling that the gate-1 frozen set is the
*computed* import closure of ``jepa_mu.mu.*`` (``frozen_paths``).

Why this module is frozen
-------------------------
It is the instrument that certifies the freeze: Phase 2's training preflight runs
``--hash-only`` before every run, and gate 1 runs the full check. If it could be edited after
the freeze, it could be edited to pass.

The three checks
----------------
1. **Freeze manifest** (``--manifest``, default ``prereg/MANIFEST-v1.sha256``; sha256sum format,
   paths relative to the repository root). Every listed file is re-hashed, and every path of
   ``required_paths(repo_root)`` must be listed: the code (``frozen_paths``) and what the
   freeze certifies besides it (controller ruling, Task 13 fix round 2; plan Task 15 Step 3):
   every ``data/manifests/*.json``, ``uv.lock``, ``prereg/predictions-v1.csv``,
   ``prereg/recipes-v1.csv`` and every file under ``prereg/mu-v1/``. The three named files are
   required whether or not they exist. The coverage half is what makes a *new* in-repo import
   of the μ code (which would silently join what μ depends on), a new dataset manifest or a
   new output file fail the check, in ``--hash-only`` and full mode alike.
2. **Filed outputs** (``--out``, default ``<repo>/prereg/mu-v1``): every line of its
   ``OUTPUTS.sha256`` (cell files, reports, ``../predictions-v1.csv``) must match, and no file
   in the output directory may be unlisted.
3. **Bitwise re-run**: ``predict.run`` into scratch space with the same inputs (``--data-root``,
   default ``<repo>/data``, or ``--fixture``), then the two ``OUTPUTS.sha256`` must list the
   same files with the same hashes. Equal listings mean every output byte is equal.

``--hash-only`` runs check 1 alone; a missing manifest is then a failure (there is nothing to
certify a training run against). It imports none of the code it certifies (no ``predict``, no
numpy), so a post-freeze edit that breaks an import is reported as ``MISMATCH <file>``, not as a
traceback (pre-run review, fix round 3). The full check runs all three; before the freeze (plan
Task 14, when ``MANIFEST-v1.sha256`` does not exist yet) check 1 is skipped with a note on stderr.

Paths. ``--repo-root`` (default: this checkout, ``REPO_ROOT``) is the base of every relative path
flag: ``--manifest`` (default ``prereg/MANIFEST-v1.sha256``), ``--out`` (default
``prereg/mu-v1``), ``--data-root`` (default ``data``) and ``--fixture``; nothing resolves against
the working directory. Checks 2 and 3 re-run the code that is *running*, with its own
pipeline.yaml, so a ``--repo-root`` other than this checkout is accepted only with
``--hash-only`` (a mixed full check is rejected with an error, not run).

Closure roots. Every ``*.py`` in ``src/jepa_mu/mu/`` is a root whether or not anything imports
it, so a module added there after the freeze fails check 1 (``UNLISTED``). Phase-2 code, such as
the step-0 |U| logger (02 §1.8, 07 D13 caveat 4), must live outside that directory.

``frozen_paths``: the transitive in-repo import closure
--------------------------------------------------------
Roots: every module in ``src/jepa_mu/mu/`` plus ``data/tokenizers.py`` and ``data/masks.py``.
Each file is parsed with ``ast`` (never imported), and every ``import jepa_mu...`` or
``from jepa_mu... import name`` anywhere in it (inside functions too, conservatively) is resolved
to a file under ``src/``; ``from package import name`` counts ``package.name`` when that is a
module. Every package ``__init__.py`` on the way is included, because importing a module runs its
parents. An in-repo name that resolves to no file raises: an import the walk cannot see would be
an unhashed dependency. For the same reason the walk raises on the ways of loading code it
cannot read, by syntax: the names ``__import__``, ``exec``, ``eval``, ``compile`` and
``__builtins__`` (called or not), any attribute named ``__import__`` or ``import_module`` (so
``builtins.__import__(...)`` and ``importlib.import_module(...)``), and any import of
``importlib``, ``runpy`` or ``builtins`` (pre-run review, fix rounds 2-3; no closure file needs
one, so there is no allowlist). Out of scope, as a syntactic walk cannot judge them: edits of
``sys.modules``, ``getattr`` with a computed name, unpickling, and file reads (below). Then every
file under ``configs/mu/`` and ``configs/backbones/``.
Third-party code is outside the closure; ``uv.lock`` pins it (check 1 requires it). The walk sees
imports, not file reads: a closure module that opened some other in-repo file would read an
unhashed input. None does; the only files μ reads are pipeline.yaml, the backbone YAMLs and the
data root (whose manifests check 1 certifies and whose arrays ``reader`` checks against them).
"""

# Nothing here loads numpy (hashing.py is numpy-free): full mode imports ``predict`` first, inside
# ``main``, and predict's first statements pin the BLAS / OpenMP threads, so the re-run is
# single-threaded from its first array (06 §6.1). --hash-only never imports it.
import argparse
import ast
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jepa_mu.utils.hashing import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]  # = predict.REPO_ROOT (a test pins it)
OUTPUTS_FILE = "OUTPUTS.sha256"  # = predict.OUTPUTS_FILE (a test pins it)
# The path flags' defaults, relative to --repo-root (module docstring, "Paths").
MANIFEST = Path("prereg/MANIFEST-v1.sha256")
OUT = Path("prereg/mu-v1")
DATA = Path("data")
ROOT_MODULE_DIRS = ("src/jepa_mu/mu",)
ROOT_FILES = ("src/jepa_mu/data/tokenizers.py", "src/jepa_mu/data/masks.py")
FROZEN_DIRS = ("configs/mu", "configs/backbones")
PACKAGE = "jepa_mu"
# Check 1 also certifies these (controller ruling, fix round 2): named files, globs, and trees.
CERTIFIED_FILES = ("uv.lock", "prereg/predictions-v1.csv", "prereg/recipes-v1.csv")
CERTIFIED_GLOBS = ("data/manifests/*.json",)
CERTIFIED_TREES = ("prereg/mu-v1",)
# Code the ast walk cannot follow: a closure file using any of these raises (module docstring).
DYNAMIC_NAMES = ("__import__", "exec", "eval", "compile", "__builtins__")
DYNAMIC_ATTRS = ("__import__", "import_module")
DYNAMIC_MODULES = ("importlib", "runpy", "builtins")


# --------------------------------------------------------------------------- the frozen set


def _module_file(src: Path, name: str) -> Path | None:
    base = src.joinpath(*name.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.is_file():
            return p
    return None


def _module_name(src: Path, path: Path) -> str:
    parts = list(path.relative_to(src).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _dynamic_import(node: ast.AST) -> str | None:
    """What makes ``node`` an import the walk cannot see, or None."""
    if isinstance(node, ast.Name) and node.id in DYNAMIC_NAMES:
        return node.id
    if isinstance(node, ast.Attribute) and node.attr in DYNAMIC_ATTRS:
        return f".{node.attr}"
    if isinstance(node, ast.Import):
        hit = [a.name for a in node.names if a.name.split(".")[0] in DYNAMIC_MODULES]
        return f"import {hit[0]}" if hit else None
    if isinstance(node, ast.ImportFrom) and not node.level:
        top = (node.module or "").split(".")[0]
        return f"from {node.module} import" if top in DYNAMIC_MODULES else None
    return None


def _imported_names(path: Path, module: str) -> set[str]:
    """Every module name ``path`` may import (absolute; relative imports resolved). Raises
    ``ImportError`` on a dynamic import (``_dynamic_import``)."""
    is_pkg = path.name == "__init__.py"
    package = module if is_pkg else module.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        what = _dynamic_import(node)
        if what is not None:
            raise ImportError(f"{path}:{node.lineno}: {what!r} is a dynamic import the frozen-set "
                              "walk cannot follow")  # fmt: skip
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                parent = ".".join(base + ([node.module] if node.module else []))
            else:
                parent = node.module or ""
            names.add(parent)
            names.update(f"{parent}.{alias.name}" for alias in node.names)
    return names


def frozen_paths(repo_root: Path = REPO_ROOT) -> list[Path]:
    """The gate-1 frozen set (module docstring), as absolute paths sorted by relative path."""
    repo_root = Path(repo_root).resolve()
    src = repo_root / "src"
    todo = [p for d in ROOT_MODULE_DIRS for p in sorted((repo_root / d).glob("*.py"))]
    todo += [repo_root / f for f in ROOT_FILES]
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"frozen-set root {path} does not exist")
        seen.add(path)
        module = _module_name(src, path)
        parents = [".".join(module.split(".")[:i]) for i in range(1, module.count(".") + 1)]
        for name in parents + sorted(_imported_names(path, module)):
            if name != PACKAGE and not name.startswith(PACKAGE + "."):
                continue
            target = _module_file(src, name)
            if target is None:
                # "from jepa_mu.x import f" also yields the candidate "jepa_mu.x.f": only a name
                # whose own parent module exists and is not a package may be a plain attribute.
                parent = _module_file(src, name.rpartition(".")[0])
                if parent is not None and parent.name != "__init__.py":
                    continue
                if parent is not None and _defines(parent, name.rpartition(".")[2]):
                    continue
                raise ImportError(f"{path}: in-repo import {name!r} resolves to no file")
            todo.append(target)
    files = set(seen)
    for d in FROZEN_DIRS:
        files.update(p for p in (repo_root / d).rglob("*") if p.is_file())
    return sorted(files, key=lambda p: p.relative_to(repo_root).as_posix())


def _defines(init: Path, name: str) -> bool:
    """Whether a package ``__init__.py`` binds ``name`` itself (so ``from pkg import name`` is not
    a submodule import)."""
    tree = ast.parse(init.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (a.asname or a.name.split(".")[0]) == name for a in node.names
        ):
            return True
    return False


# --------------------------------------------------------------------------- sha256sum files


def read_sha256_file(path: Path) -> dict[str, str]:
    """``{path: sha256}`` from sha256sum output (``<64 hex>  <path>`` or ``<64 hex> *<path>``)."""
    entries: dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        digest, sep, mode, name = line[:64], line[64:65], line[65:66], line[66:]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or sep != " " \
                or mode not in (" ", "*") or not name:  # fmt: skip
            raise ValueError(f"{path}:{n}: not a sha256sum line: {line!r}")
        if name in entries:
            raise ValueError(f"{path}:{n}: {name} is listed twice")
        entries[name] = digest
    return entries


def _check_listing(base: Path, listing: dict[str, str]) -> list[str]:
    problems = []
    for name in sorted(listing):
        p = base / name
        if not p.is_file():
            problems.append(f"MISSING {name}")
        elif sha256_file(p) != listing[name]:
            problems.append(f"MISMATCH {name}")
    return problems


def required_paths(repo_root: Path = REPO_ROOT) -> list[str]:
    """Every path check 1 requires the manifest to list, relative to ``repo_root`` and sorted:
    ``frozen_paths``, ``CERTIFIED_FILES`` (present or not: an absent file cannot be listed
    either), and every existing file matching ``CERTIFIED_GLOBS`` or under ``CERTIFIED_TREES``."""
    repo_root = Path(repo_root).resolve()
    found = list(frozen_paths(repo_root))
    for pattern in CERTIFIED_GLOBS:
        found += repo_root.glob(pattern)
    for tree in CERTIFIED_TREES:
        found += (repo_root / tree).rglob("*")
    rel = {p.relative_to(repo_root).as_posix() for p in found if p.is_file()}
    return sorted(rel | set(CERTIFIED_FILES))


def check_manifest(repo_root: Path, manifest: Path) -> list[str]:
    """Check 1: every listed file re-hashed; every ``required_paths`` path listed. A missing
    manifest is one ``MISSING`` line, relative to the repo root when it lies inside it and
    absolute otherwise."""
    repo_root = Path(repo_root).resolve()
    manifest = manifest if manifest.is_absolute() else repo_root / manifest
    if not manifest.is_file():
        shown = manifest.resolve()
        inside = shown.is_relative_to(repo_root)
        return [f"MISSING {shown.relative_to(repo_root).as_posix() if inside else shown}"]
    listing = read_sha256_file(manifest)
    problems = _check_listing(repo_root, listing)
    problems += [f"UNLISTED {rel}" for rel in required_paths(repo_root) if rel not in listing]
    return problems


def check_outputs(out: Path) -> list[str]:
    """Check 2: the filed outputs against their own ``OUTPUTS.sha256``; nothing unlisted."""
    out = Path(out)
    listing_path = out / OUTPUTS_FILE
    if not listing_path.is_file():
        return [f"MISSING {listing_path}"]
    listing = read_sha256_file(listing_path)
    problems = _check_listing(out, listing)
    present = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    for rel in sorted(present - set(listing) - {OUTPUTS_FILE}):
        problems.append(f"UNLISTED {rel}")
    return problems


def check_rerun(cfg: Any, data_root: Path, out: Path) -> list[str]:
    """Check 3: a fresh ``predict.run`` (``cfg`` a ``predict.Config``) must reproduce the filed
    ``OUTPUTS.sha256`` exactly."""
    from jepa_mu.mu import predict

    filed_path = Path(out) / OUTPUTS_FILE
    filed = read_sha256_file(filed_path) if filed_path.is_file() else {}
    with tempfile.TemporaryDirectory(prefix="mu-verify-") as tmp:
        fresh_out = Path(tmp) / Path(out).name
        predict.run(cfg, data_root, fresh_out, log=lambda msg: None)
        fresh = read_sha256_file(fresh_out / OUTPUTS_FILE)
    names = sorted(set(filed) | set(fresh))
    return [f"RERUN-DIFFERS {n}" for n in names if filed.get(n) != fresh.get(n)]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -I -m jepa_mu.mu.verify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--hash-only", action="store_true", help="check the freeze manifest only")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT,
                    help="the base of every relative path (default: this checkout)")  # fmt: skip
    ap.add_argument("--manifest", type=Path, default=MANIFEST, help=f"default: {MANIFEST}")
    ap.add_argument("--out", type=Path, default=OUT, help=f"default: {OUT}")
    ap.add_argument("--data-root", type=Path, default=None, help=f"default: {DATA}")
    ap.add_argument("--fixture", type=Path, default=None, help="as predict --fixture")
    args = ap.parse_args(argv)
    if args.fixture is not None and args.data_root is not None:
        ap.error("--fixture DIR is the data root; do not also pass --data-root")
    repo_root = Path(args.repo_root).resolve()
    if not args.hash_only and repo_root != REPO_ROOT:
        ap.error(f"--repo-root {repo_root} is not this checkout ({REPO_ROOT}): checks 2 and 3 "
                 "re-run the running code, so only --hash-only may point elsewhere")  # fmt: skip

    def at_root(p: Path) -> Path:
        return p if p.is_absolute() else repo_root / p

    manifest = at_root(args.manifest)
    problems: list[str] = []
    if args.hash_only or manifest.is_file():
        problems += check_manifest(repo_root, manifest)
    else:
        print(f"note: {manifest} does not exist (pre-freeze); code hashes not checked",
              file=sys.stderr)  # fmt: skip
    if not args.hash_only:
        from jepa_mu.mu import predict  # before numpy: its first statements pin the threads

        out = at_root(args.out)
        fixture = at_root(args.fixture) if args.fixture is not None else None
        data_root = fixture if fixture is not None else at_root(args.data_root or DATA)
        problems += check_outputs(out)
        problems += check_rerun(predict.load_config(fixture), data_root, out)
    for line in problems:
        print(line)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
