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
   paths relative to the repository root). Every listed file is re-hashed, and every file of
   ``frozen_paths(repo_root)`` must be listed. The second half is what makes a *new* in-repo
   import of the μ code (which would silently join what μ depends on) fail the check.
2. **Filed outputs** (``--out``, default ``prereg/mu-v1``): every line of its ``OUTPUTS.sha256``
   (cell files, reports, ``../predictions-v1.csv``) must match, and no file in the output
   directory may be unlisted.
3. **Bitwise re-run**: ``predict.run`` into scratch space with the same inputs (``--data-root``
   or ``--fixture``), then the two ``OUTPUTS.sha256`` must list the same files with the same
   hashes. Equal listings mean every output byte is equal.

``--hash-only`` runs check 1 alone; a missing manifest is then a failure (there is nothing to
certify a training run against). The full check runs all three; before the freeze (plan Task 14,
when ``MANIFEST-v1.sha256`` does not exist yet) check 1 is skipped with a note on stderr.

``frozen_paths``: the transitive in-repo import closure
--------------------------------------------------------
Roots: every module in ``src/jepa_mu/mu/`` plus ``data/tokenizers.py`` and ``data/masks.py``.
Each file is parsed with ``ast`` (never imported), and every ``import jepa_mu...`` or
``from jepa_mu... import name`` anywhere in it (inside functions too, conservatively) is resolved
to a file under ``src/``; ``from package import name`` counts ``package.name`` when that is a
module. Every package ``__init__.py`` on the way is included, because importing a module runs its
parents. An in-repo name that resolves to no file raises: an import the walk cannot see would be
an unhashed dependency. Then every file under ``configs/mu/`` and ``configs/backbones/``.
Third-party code is outside the closure; ``uv.lock`` pins it (plan Task 15 hashes it too).
"""

# predict's first statements pin the BLAS / OpenMP threads; importing it before anything that
# loads numpy is what makes the re-run single-threaded from its first array (06 §6.1).
from jepa_mu.mu import predict  # isort: skip

import argparse
import ast
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.utils.hashing import sha256_file

REPO_ROOT = predict.REPO_ROOT
MANIFEST = Path("prereg/MANIFEST-v1.sha256")
ROOT_MODULE_DIRS = ("src/jepa_mu/mu",)
ROOT_FILES = ("src/jepa_mu/data/tokenizers.py", "src/jepa_mu/data/masks.py")
FROZEN_DIRS = ("configs/mu", "configs/backbones")
PACKAGE = "jepa_mu"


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


def _imported_names(path: Path, module: str) -> set[str]:
    """Every module name ``path`` may import (absolute; relative imports resolved)."""
    is_pkg = path.name == "__init__.py"
    package = module if is_pkg else module.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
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


def check_manifest(repo_root: Path, manifest: Path) -> list[str]:
    """Check 1: every listed file re-hashed; every frozen-set file listed."""
    repo_root = Path(repo_root).resolve()
    manifest = manifest if manifest.is_absolute() else repo_root / manifest
    if not manifest.is_file():
        return [f"MISSING {manifest.relative_to(repo_root).as_posix()}"]
    listing = read_sha256_file(manifest)
    problems = _check_listing(repo_root, listing)
    for p in frozen_paths(repo_root):
        rel = p.relative_to(repo_root).as_posix()
        if rel not in listing:
            problems.append(f"UNLISTED {rel}")
    return problems


def check_outputs(out: Path) -> list[str]:
    """Check 2: the filed outputs against their own ``OUTPUTS.sha256``; nothing unlisted."""
    out = Path(out)
    listing_path = out / predict.OUTPUTS_FILE
    if not listing_path.is_file():
        return [f"MISSING {listing_path}"]
    listing = read_sha256_file(listing_path)
    problems = _check_listing(out, listing)
    present = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    for rel in sorted(present - set(listing) - {predict.OUTPUTS_FILE}):
        problems.append(f"UNLISTED {rel}")
    return problems


def check_rerun(cfg: predict.Config, data_root: Path, out: Path) -> list[str]:
    """Check 3: a fresh ``predict.run`` must reproduce the filed ``OUTPUTS.sha256`` exactly."""
    filed_path = Path(out) / predict.OUTPUTS_FILE
    filed = read_sha256_file(filed_path) if filed_path.is_file() else {}
    with tempfile.TemporaryDirectory(prefix="mu-verify-") as tmp:
        fresh_out = Path(tmp) / Path(out).name
        predict.run(cfg, data_root, fresh_out, log=lambda msg: None)
        fresh = read_sha256_file(fresh_out / predict.OUTPUTS_FILE)
    names = sorted(set(filed) | set(fresh))
    return [f"RERUN-DIFFERS {n}" for n in names if filed.get(n) != fresh.get(n)]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -I -m jepa_mu.mu.verify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--hash-only", action="store_true", help="check the freeze manifest only")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--manifest", type=Path, default=MANIFEST, help="relative to --repo-root")
    ap.add_argument("--out", type=Path, default=Path("prereg/mu-v1"))
    ap.add_argument("--data-root", type=Path, default=None, help="default: data")
    ap.add_argument("--fixture", type=Path, default=None, help="as predict --fixture")
    args = ap.parse_args(argv)
    if args.fixture is not None and args.data_root is not None:
        ap.error("--fixture DIR is the data root; do not also pass --data-root")
    repo_root = Path(args.repo_root).resolve()
    manifest = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest

    problems: list[str] = []
    if args.hash_only or manifest.is_file():
        problems += check_manifest(repo_root, manifest)
    else:
        print(f"note: {manifest} does not exist (pre-freeze); code hashes not checked",
              file=sys.stderr)  # fmt: skip
    if not args.hash_only:
        problems += check_outputs(args.out)
        data_root = args.fixture if args.fixture is not None else (args.data_root or Path("data"))
        problems += check_rerun(predict.load_config(args.fixture), data_root, args.out)
    for line in problems:
        print(line)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
