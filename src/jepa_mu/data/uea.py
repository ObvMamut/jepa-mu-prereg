"""UEA Multivariate Archive 2018 time-series pool rows (03 §1b.2 rows 3 and 15; §2.1).

PenDigits (primary TS-3, 2 channels x 8) and SpokenArabicDigits (alternate; R4b: unequal length,
13 channels, fixed length L = max over the train split = 93, asserted). Fetching and all
preprocessing are shared with the UCR rows in ``ts_common``; any edit to this module re-versions
both datasets defined here.
"""

from functools import partial
from pathlib import Path

from jepa_mu.data.registry import DatasetEntry, register
from jepa_mu.data.ts_common import TsSpec, fetch_aeon, prepare_ts

_LOADER = "aeon==1.6.0"
_LICENSE = (
    "Free for research use; the archive carries no OSI license text. Citation requested: "
    "Bagnall et al., The UEA multivariate time series classification archive, 2018."
)

# slug -> (spec, role, slot, Zenodo record id as listed in aeon.datasets.tsc_datasets.tsc_zenodo)
POOL = {
    "pendigits": (
        TsSpec(
            "pendigits", "PenDigits",
            {"train": 7494, "test": 3498, "length": 8, "channels": 2, "classes": 10},
        ),
        "primary", "TS-3", 11206259,
    ),
    "spokenarabicdigits": (  # R4b
        TsSpec(
            "spokenarabicdigits", "SpokenArabicDigits",
            {"train": 6599, "test": 2199, "length": 93, "channels": 13, "classes": 10},
            length_rule="max_train",
        ),
        "alternate", "TS-alt", 18734026,
    ),
}  # fmt: skip


def prep_pendigits(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["pendigits"][0])


def prep_spokenarabicdigits(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["spokenarabicdigits"][0])


_PREPS = {"pendigits": prep_pendigits, "spokenarabicdigits": prep_spokenarabicdigits}

ENTRIES = tuple(
    register(
        DatasetEntry(
            slug=slug,
            domain="ts",
            role=role,
            fetch=partial(fetch_aeon, spec.aeon_name),
            prep=_PREPS[slug],
            published_counts=dict(spec.published_counts),
            prep_config=spec.config(),
            meta={
                "name": spec.aeon_name,
                "slot": slot,
                "source_url": f"https://zenodo.org/records/{record}",
                "loader": _LOADER,
                "license_note": _LICENSE,
            },
            raw_subdir=f"ucr_uea/{slug}",
        )
    )
    for slug, (spec, role, slot, record) in POOL.items()
)
