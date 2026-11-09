"""Byte-deterministic array files for processed/ (03 §7: delete + regenerate must be identical).

Lives in its own small module so that its source can be part of ``prep_version`` without every
edit to the registry re-versioning every dataset.
"""

import zipfile
from pathlib import Path

import numpy as np


def write_npz(path: Path, **arrays: np.ndarray) -> None:
    """Byte-deterministic ``.npz`` (``np.savez`` stamps the current time into the zip header,
    which would break the "delete + regenerate must be byte-identical" rule of 03 §7)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            with zf.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arrays[name]), allow_pickle=False)
