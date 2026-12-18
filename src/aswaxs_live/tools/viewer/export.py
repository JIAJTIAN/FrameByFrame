"""Export ViewCurves as XAnoS .dat files (the I-q viewer's export format)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aswaxs_live.reduction.xanos_export import write_xanos_curve_file
from aswaxs_live.tools.iq_viewer.viewer import H5CurveRecord, _safe_filename, _write_curve_export, _xanos_dat_path
from aswaxs_live.tools.viewer.curves import ViewCurve


def export_file_name(curve: ViewCurve) -> str:
    return _safe_filename(curve.label) + ".dat"


def export_view_curve(path: Path, curve: ViewCurve) -> Path:
    """Write *curve* as shown (background subtracted, scaled); Files curves keep their analysis.h5 header."""
    background = curve.background_label or None
    factor = curve.background_factor if background else None
    if isinstance(curve.record, H5CurveRecord):
        _write_curve_export(
            path, curve.q, curve.intensity, curve.sigma, label=curve.label, record=curve.record,
            background_label=background, background_factor=factor,
        )
        return _xanos_dat_path(path)
    extra: dict[str, object] = {"viewer_label": curve.label, "origin": curve.origin, "normalization": curve.level}
    if curve.inputs:
        extra["inputs"] = "; ".join(curve.inputs)
    if background:
        extra["background_label"] = background
        extra["background_factor"] = float(factor)
    return write_xanos_curve_file(
        _xanos_dat_path(path),
        curve.q,
        curve.intensity,
        curve.sigma,
        analysis_h5=curve.source_path or "",
        h5_data_path="",
        output_name=curve.label,
        energy_kev=np.nan if curve.energy_kev is None else float(curve.energy_kev),
        metadata_extra=extra,
    )
