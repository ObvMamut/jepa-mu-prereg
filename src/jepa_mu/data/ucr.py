"""UCR Archive 2018 time-series pool rows (03 §1b.2 rows 1, 2, 10-14; §2.1).

Seven univariate datasets, fetched with ``ts_common.fetch_aeon`` into
``data/raw/ucr_uea/<slug>/<Name>/``: it reads the per-dataset Zenodo record that aeon 1.6.0
lists in ``tsc_zenodo`` (the TSML community copy of the archive), downloads and checks every file
itself (size + checksum, resumable), and only then parses it with aeon's ``load_classification``.
All preprocessing is in ``ts_common``; this module is the pool declaration: archive name,
pre-registered counts (03 §1b.3) and the one irregularity rule.

Each ``prep_*`` is a separate function so that ``prep_version`` hashes a distinct function per
dataset; all of them share this module's source, so any edit here re-versions all seven.
"""

from functools import partial
from pathlib import Path

from jepa_mu.data.registry import DatasetEntry, register
from jepa_mu.data.ts_common import TsSpec, fetch_aeon, prepare_ts

_LOADER = "aeon==1.6.0"
_LICENSE = (
    "Free for research use; the archive carries no OSI license text. Citation requested: "
    "Dau et al., The UCR time series archive, IEEE/CAA J. Autom. Sinica 6(6):1293-1305, 2019."
)


def _counts(train: int, test: int, length: int, classes: int) -> dict:
    return {"train": train, "test": test, "length": length, "channels": 1, "classes": classes}


# slug -> (spec, role, slot, Zenodo record id as listed in aeon.datasets.tsc_datasets.tsc_zenodo)
POOL = {
    "forda": (TsSpec("forda", "FordA", _counts(3601, 1320, 500, 2)), "primary", "TS-1", 11191164),
    "elecdev": (
        TsSpec("elecdev", "ElectricDevices", _counts(8926, 7711, 96, 7)),
        "primary", "TS-2", 11190880,
    ),
    "starlightcurves": (
        TsSpec("starlightcurves", "StarLightCurves", _counts(1000, 8236, 1024, 3)),
        "alternate", "TS-alt", 11198308,
    ),
    "wafer": (TsSpec("wafer", "Wafer", _counts(1000, 6164, 152, 2)), "alternate", "TS-alt", 11198387),
    "twopatterns": (
        TsSpec("twopatterns", "TwoPatterns", _counts(1000, 4000, 128, 4)),
        "alternate", "TS-alt", 11198356,
    ),
    "crop": (TsSpec("crop", "Crop", _counts(7200, 16800, 46, 24)), "alternate", "TS-alt", 11186344),
    "melbournepedestrian": (  # R4a: the one UCR pool row with missing values (and two ragged test series)
        TsSpec(
            "melbournepedestrian", "MelbournePedestrian", _counts(1194, 2439, 24, 10),
            nan_rule="interp", length_rule="nan_pad",
        ),
        "alternate", "TS-alt", 11197762,
    ),
}  # fmt: skip


def prep_forda(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["forda"][0])


def prep_elecdev(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["elecdev"][0])


def prep_starlightcurves(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["starlightcurves"][0])


def prep_wafer(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["wafer"][0])


def prep_twopatterns(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["twopatterns"][0])


def prep_crop(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["crop"][0])


def prep_melbournepedestrian(raw_dir: Path, out_dir: Path) -> None:
    prepare_ts(raw_dir, out_dir, POOL["melbournepedestrian"][0])


_PREPS = {slug: globals()[f"prep_{slug}"] for slug in POOL}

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
