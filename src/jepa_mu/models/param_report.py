"""Gate-1 parameter report: exact per-(dataset, family) counts of the frozen recipes (01 §8).

    python -m jepa_mu.models.param_report --out prereg/recipes-v1.csv [--force]

Why it exists: the pre-registration pins the recipe parametrization by this file's hash (plan
Task 15), so the recipe is auditable as numbers, not prose. Every count is read off the built torch
modules (``n_params``), never computed from the spec's arithmetic; the tests check the modules
against that arithmetic instead (``tests/models/test_models.py``). Nothing runs a forward pass, and
everything is built on the CPU.

Rows: the 20 dataset rows of 03 §1b × {b1, b2, b3} = 60 lines after the header, sorted by
``cell_id`` = ``{dataset}__{backbone}`` (the cell-id form of ``predictions-v1.csv``). The 17 smoke
rows (``cifar100ctx*``, ``cifar100pis*``, 03 §1b.5) are left out: they reuse the anchor's
tokenizer and so its models, and their lines would repeat ``cifar100``'s.

Columns, all integers except the first four: ``cell_id, dataset, backbone, kind, n_tokens,
n_coords`` (N = Σ token widths, 07 D2), ``embed_params`` (the 01 §4.2 input stage: Linear,
positional and channel embeddings, mask vector), ``trunk_params``, ``predictor_params`` (with its
positional table at this dataset's T), ``total_params`` = the sum of the three. The EMA teacher is
a copy of the encoder and adds no trainable parameter; the Arm-S head, (d_fam + 1) · n_classes
(01 §4.7), is not part of the JEPA recipe and is not listed.

The tabular rows' token widths come from the train level counts (03 R6), so they read
``{data_root}/manifests/{slug}.json`` and the report runs after the manifests exist (plan Task 14
Step 6). A missing manifest is an error, never a skipped row.

The output is certified (the pre-registration MANIFEST lists ``prereg/recipes-v1.csv``), so an
existing ``--out`` is refused with exit 1 unless ``--force`` is given, as ``mu/predict.py`` never
overwrites its outputs. The ``--data-root`` and ``--recipes-root`` defaults are anchored on the
repository (``REPO_ROOT``, the ``mu/verify.py`` convention), not on the working directory.
"""

import argparse
import csv
import io
import os
import sys
from pathlib import Path

from jepa_mu.data.registry import DEFAULT_DATA_ROOT, manifest_path, read_manifest
from jepa_mu.data.tokenizers import TAB_SLUGS, TOKENIZER_SPECS, TokenizerSpec, spec_for
from jepa_mu.models.encoders import build_encoder, n_params
from jepa_mu.models.predictors import build_predictor
from jepa_mu.models.recipes import RECIPE_NAMES, load_recipe

REPO_ROOT = Path(__file__).resolve().parents[3]  # as mu/verify.py; a test pins the recipes root
RECIPES_ROOT = REPO_ROOT / "configs" / "backbones"
SMOKE_PREFIXES = ("cifar100ctx", "cifar100pis")  # 03 §1b.5: mu cells over the anchor's arrays
DATASETS = (*(s for s in TOKENIZER_SPECS if not s.startswith(SMOKE_PREFIXES)), *TAB_SLUGS)
COLUMNS = (
    "cell_id",
    "dataset",
    "backbone",
    "kind",
    "n_tokens",
    "n_coords",
    "embed_params",
    "trunk_params",
    "predictor_params",
    "total_params",
)


def _spec(slug: str, data_root: Path) -> TokenizerSpec:
    if slug not in TAB_SLUGS:
        return spec_for(slug, {})
    manifest = read_manifest(slug, data_root)
    if manifest is None:
        raise FileNotFoundError(f"{slug}: no manifest at {manifest_path(slug, data_root)}")
    return spec_for(slug, manifest)


def report_rows(data_root: Path, recipes_root: Path) -> list[dict[str, str | int]]:
    """One row per (dataset, backbone), sorted by ``cell_id``."""
    specs = {slug: _spec(slug, data_root) for slug in DATASETS}
    rows = []
    for name in RECIPE_NAMES:
        recipe = load_recipe(name, recipes_root)
        for slug, spec in specs.items():
            enc = build_encoder(recipe, spec)
            parts = (n_params(enc.embed), n_params(enc.trunk))
            pred = n_params(build_predictor(recipe, spec.n_tokens))
            rows.append(
                {
                    "cell_id": f"{slug}__{name}",
                    "dataset": slug,
                    "backbone": name,
                    "kind": spec.kind,
                    "n_tokens": spec.n_tokens,
                    "n_coords": sum(spec.width),
                    "embed_params": parts[0],
                    "trunk_params": parts[1],
                    "predictor_params": pred,
                    "total_params": sum(parts) + pred,
                }
            )
    return sorted(rows, key=lambda r: str(r["cell_id"]))


def write_report(out: Path, rows: list[dict[str, str | int]]) -> None:
    """UTF-8, ``\\n`` line ends, written atomically (a crash never leaves a half-written file)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    os.replace(tmp, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jepa_mu.models.param_report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--out", type=Path, required=True, help="the CSV to write")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                    help="where manifests/{slug}.json live (tabular rows read them)")  # fmt: skip
    ap.add_argument("--recipes-root", type=Path, default=RECIPES_ROOT,
                    help="default: <repo>/configs/backbones, from any cwd")  # fmt: skip
    ap.add_argument("--force", action="store_true",
                    help="replace an existing --out (the CSV is certified)")  # fmt: skip
    args = ap.parse_args(argv)
    if args.out.exists() and not args.force:
        msg = f"{args.out} exists; refusing to overwrite a certified output (--force replaces it)"
        print(msg, file=sys.stderr)
        return 1
    write_report(args.out, report_rows(args.data_root, args.recipes_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
