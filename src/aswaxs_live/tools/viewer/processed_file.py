"""Save the Processed list to one HDF5 file and read it back."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.tools.viewer.curves import LEVEL_MONITOR, ViewCurve
from aswaxs_live.tools.viewer.file_kind import PROCESSED_ATTR

PROCESSED_GROUP = "processed"


def save_processed(path: str | Path, curves: list[ViewCurve]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs[PROCESSED_ATTR] = 1
        handle.attrs["created_by"] = "FrameByFrame Viewer"
        root = handle.create_group(PROCESSED_GROUP)
        for number, curve in enumerate(curves):
            group = root.create_group(f"{number:04d}")
            group.create_dataset("q", data=np.asarray(curve.q, dtype=float))
            group.create_dataset("I", data=np.asarray(curve.intensity, dtype=float))
            if curve.sigma is not None:
                group.create_dataset("sigma", data=np.asarray(curve.sigma, dtype=float))
            group.attrs["label"] = curve.label
            group.attrs["kind"] = curve.kind
            group.attrs["level"] = curve.level
            group.attrs["energy_kev"] = np.nan if curve.energy_kev is None else float(curve.energy_kev)
            group.attrs["inputs"] = json.dumps(list(curve.inputs))
            group.attrs["background_label"] = curve.background_label
            group.attrs["background_factor"] = (
                np.nan if curve.background_factor is None else float(curve.background_factor)
            )
            group.attrs["source_path"] = curve.source_path
            for key in ("cf", "thickness", "xrf_bkg"):
                value = getattr(curve, key)
                group.attrs[key] = np.nan if value is None else float(value)


def _optional_float(value: object) -> float | None:
    number = float(value)
    return None if not np.isfinite(number) else number


def _absolute_scale(attrs) -> float | None:
    cf = _optional_float(attrs.get("cf", np.nan))
    thickness = _optional_float(attrs.get("thickness", np.nan))
    return cf / thickness if cf is not None and thickness is not None and cf > 0 and thickness > 0 else None


def load_processed(path: str | Path) -> list[ViewCurve]:
    curves: list[ViewCurve] = []
    with h5py.File(Path(path), "r") as handle:
        root = handle.get(PROCESSED_GROUP)
        if root is None:
            return curves
        for name in sorted(root):
            group = root[name]
            attrs = group.attrs
            curves.append(
                ViewCurve(
                    label=str(attrs.get("label", name)),
                    q=np.asarray(group["q"][()], dtype=float),
                    intensity=np.asarray(group["I"][()], dtype=float),
                    sigma=np.asarray(group["sigma"][()], dtype=float) if "sigma" in group else None,
                    kind=str(attrs.get("kind", "")),
                    level=str(attrs.get("level", LEVEL_MONITOR)),
                    energy_kev=_optional_float(attrs.get("energy_kev", np.nan)),
                    origin="processed",
                    source_path=str(attrs.get("source_path", "")),
                    inputs=tuple(json.loads(str(attrs.get("inputs", "[]")))),
                    background_label=str(attrs.get("background_label", "")),
                    background_factor=_optional_float(attrs.get("background_factor", np.nan)),
                    absolute_scale=_absolute_scale(attrs),
                    cf=_optional_float(attrs.get("cf", np.nan)),
                    thickness=_optional_float(attrs.get("thickness", np.nan)),
                    xrf_bkg=_optional_float(attrs.get("xrf_bkg", np.nan)),
                )
            )
    return curves
