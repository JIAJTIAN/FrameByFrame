"""Work out what an HDF5 file is, so the viewer can list it the right way."""

from __future__ import annotations

from pathlib import Path

import h5py

from aswaxs_live.reduction.frame_curves import FRAME_CURVES_GROUP
from aswaxs_live.tools.iq_viewer.viewer import discover_iq_curves

FILE_ANALYSIS = "analysis"
FILE_FRAMES_1D = "frames_1d"
FILE_RAW = "raw"
FILE_PROCESSED = "processed"
FILE_UNKNOWN = "unknown"
PROCESSED_ATTR = "fbf_processed"
RAW_DATASET_PATH = "entry/data/data"  # the online reducer's default detector image dataset


def classify_h5(path: str | Path, raw_dataset_path: str = RAW_DATASET_PATH) -> tuple[str, str]:
    """(kind, reason). The file is opened read-only; *reason* explains an unknown file."""
    path = Path(path)
    try:
        with h5py.File(path, "r") as handle:
            if FRAME_CURVES_GROUP in handle:
                return FILE_FRAMES_1D, ""
            if int(handle.attrs.get(PROCESSED_ATTR, 0) or 0) == 1:
                return FILE_PROCESSED, ""
            image = handle.get(raw_dataset_path)
            if isinstance(image, h5py.Dataset) and image.ndim >= 2:
                return FILE_RAW, ""
            if discover_iq_curves(handle, path, path.name):
                return FILE_ANALYSIS, ""
    except OSError as exc:
        return FILE_UNKNOWN, f"cannot read this file as HDF5 ({exc})"
    return FILE_UNKNOWN, "no I(q) curves, frames_1d rows or detector image found"
