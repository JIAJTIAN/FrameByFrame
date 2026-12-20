"""Export ViewCurves as an ASWAXS-format series (the .dat files XAnoS reads).

The series has the pipeline's layout: ``energy_001_<name>_final.dat``,
``energy_002_<name>_final.dat`` ... in ascending energy, and ``aswaxs_file_list.txt``
listing them in that order. The intensity is always the unscaled I (a background
subtraction as shown stays applied); the curve's CF and thickness go in the header,
where XAnoS applies them.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction.xanos_export import (
    ASWAXS_FILE_LIST_NAME,
    _fallback_energy_values,
    _safe_output_name,
    write_xanos_curve_file,
)
from aswaxs_live.tools.iq_viewer.viewer import H5CurveRecord, _row_energy, _safe_filename, _write_curve_export, _xanos_dat_path
from aswaxs_live.tools.viewer.curves import SAME_ENERGY_KEV, ViewCurve

RAW_ENERGY_KEY = "Mono_Energy"
_RAW_ENERGY_PATHS = (f"entry/instrument/NDAttributes/{RAW_ENERGY_KEY}", RAW_ENERGY_KEY)
_RAW_SCAN_SUFFIX = re.compile(r"_S_\d+(?:_\d+)*$")
_ASAXS_OUTPUT_PATH = re.compile(r"^/entry/asaxs_outputs/([^/]+)/")


class ExportRefused(ValueError):
    """The selected curves cannot be written as an ASWAXS-format series."""


def export_file_name(curve: ViewCurve) -> str:
    return _safe_filename(curve.label) + ".dat"


def series_file_name(name: str, number: int) -> str:
    return f"energy_{number:03d}_{_safe_output_name(name)}_final.dat"


# ---- energy -------------------------------------------------------------------------------------


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _record_energy(record: H5CurveRecord) -> float | None:
    """The energy of an analysis.h5 curve row, read again from its group (never another row's)."""
    path = Path(record.h5_path or "")
    if not record.h5_path or not path.is_file():
        return None
    with h5py.File(path, "r") as handle:
        group = handle.get(record.group_path)
        if not isinstance(group, h5py.Group):
            return None
        energy = _row_energy(group, group.get("energy"), record.row)
        if energy is None and record.row is not None:
            # Older files keep the energies of these rows in another processing branch.
            rows = int(handle[record.i_path].shape[0]) if record.i_path in handle and handle[record.i_path].ndim > 1 else 1
            values = _fallback_energy_values(handle, rows)
            if int(record.row) < values.size:
                energy = _finite(values[int(record.row)])
    return energy


def raw_file_energy(path: str | Path) -> float | None:
    """Mono_Energy of a raw detector file (opened read-only), or None."""
    path = Path(path)
    if path.suffix.lower() not in (".h5", ".hdf5", ".hdf", ".nxs") or not path.is_file():
        return None
    with h5py.File(path, "r") as handle:
        for name in _RAW_ENERGY_PATHS:
            dataset = handle.get(name)
            if isinstance(dataset, h5py.Dataset) and dataset.size:
                return _finite(np.asarray(dataset[()]).reshape(-1)[0])
    return None


def curve_energy(curve: ViewCurve) -> float | None:
    """The curve's energy (keV): its own, else read again from its source file's metadata."""
    energy = _finite(curve.energy_kev)
    if energy is not None:
        return energy
    try:
        if isinstance(curve.record, H5CurveRecord):
            energy = _record_energy(curve.record)
        if energy is None and curve.source_path:
            energy = raw_file_energy(curve.source_path)
    except (OSError, KeyError, ValueError):
        return None
    return energy


def same_energy_groups(curves: list[ViewCurve], energies: list[float | None] | None = None) -> list[list[int]]:
    """Indices of curves sharing one energy (within 0.5 eV), each group in list order."""
    energies = [curve_energy(curve) for curve in curves] if energies is None else energies
    known = sorted((energy, index) for index, energy in enumerate(energies) if energy is not None)
    groups: list[list[int]] = []
    current: list[int] = []
    previous: float | None = None
    for energy, index in known:
        if previous is not None and energy - previous <= SAME_ENERGY_KEV + 1e-12:
            current.append(index)
        else:
            if len(current) > 1:
                groups.append(sorted(current))
            current = [index]
        previous = energy
    if len(current) > 1:
        groups.append(sorted(current))
    return groups


def same_energy_text(curves: list[ViewCurve], groups: list[list[int]], energies: list[float | None]) -> str:
    lines = []
    for group in groups:
        names = ", ".join(curves[index].label for index in group)
        lines.append(f"{energies[group[0]]:.4f} keV: {names}")
    return "\n".join(lines)


def export_order(energies: list[float | None]) -> list[int]:
    """Ascending energy; equal energies keep their list order."""
    return sorted(range(len(energies)), key=lambda index: (float(energies[index]), index))  # type: ignore[arg-type]


def missing_energy_message(curves: list[ViewCurve], energies: list[float | None]) -> str:
    missing = [curve.label for curve, energy in zip(curves, energies) if energy is None]
    if not missing:
        return ""
    return (
        f"Not exported: no energy for {len(missing)} curve(s), in the curve nor in its source file's metadata: "
        + "; ".join(missing) + "."
    )


# ---- name ---------------------------------------------------------------------------------------


def _source_name(curve: ViewCurve) -> str:
    record = curve.record if isinstance(curve.record, H5CurveRecord) else None
    if record is not None:
        match = _ASAXS_OUTPUT_PATH.match(record.group_path or "")
        if match:
            return match.group(1)
    path = (record.h5_path if record is not None else None) or curve.source_path
    if not path:
        return ""
    stem = Path(path).stem
    for suffix in ("_analysis", "_processed"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return _RAW_SCAN_SUFFIX.sub("", stem)


def default_export_name(curves: list[ViewCurve]) -> str:
    """The selection's sample / output name: shared by all curves, else their common start."""
    names = list(dict.fromkeys(name for name in (_source_name(curve) for curve in curves) if name))
    if len(names) == 1:
        return _safe_output_name(names[0])
    prefix = os.path.commonprefix(names).rstrip("_-. ") if names else ""
    return _safe_output_name(prefix) if prefix else "curves"


# ---- writing ------------------------------------------------------------------------------------


def series_paths(folder: str | Path, name: str, count: int) -> list[Path]:
    folder = Path(folder)
    return [folder / series_file_name(name, number) for number in range(1, count + 1)] + [folder / ASWAXS_FILE_LIST_NAME]


def export_aswaxs_series(
    folder: str | Path,
    name: str,
    curves: list[ViewCurve],
    energies: list[float | None] | None = None,
) -> list[Path]:
    """Write *curves* as ``energy_NNN_<name>_final.dat`` in ascending energy, plus the file list.

    Refused (nothing written) when a curve has no energy. Returns the .dat files in order,
    then the list file.
    """
    if not curves:
        raise ExportRefused("Select the curves to export.")
    energies = [curve_energy(curve) for curve in curves] if energies is None else list(energies)
    message = missing_energy_message(curves, energies)
    if message:
        raise ExportRefused(message)
    name = _safe_output_name(name)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for number, index in enumerate(export_order(energies), start=1):
        written.append(
            export_view_curve(folder / series_file_name(name, number), curves[index],
                              energy_kev=float(energies[index]), energy_index=number, output_name=name)  # type: ignore[arg-type]
        )
    list_path = folder / ASWAXS_FILE_LIST_NAME
    list_path.write_text("".join(f"{path}\n" for path in written), encoding="utf-8")
    return written + [list_path]


def export_view_curve(
    path: Path,
    curve: ViewCurve,
    *,
    energy_kev: float | None = None,
    energy_index: int | None = None,
    output_name: str | None = None,
) -> Path:
    """Write *curve* as given (background subtracted, never CF-scaled); Files curves keep their
    analysis.h5 header (CF, thickness, xrf_bkg)."""
    background = curve.background_label or None
    factor = curve.background_factor if background else None
    if energy_kev is None:
        energy_kev = curve_energy(curve)
    if isinstance(curve.record, H5CurveRecord):
        _write_curve_export(
            path, curve.q, curve.intensity, curve.sigma, label=curve.label, record=curve.record,
            background_label=background, background_factor=factor,
            energy_kev=energy_kev, energy_index=energy_index, output_name=output_name,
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
        output_name=output_name or curve.label,
        energy_index=int(energy_index or 1),
        energy_kev=np.nan if energy_kev is None else float(energy_kev),
        cf=1.0 if curve.cf is None else float(curve.cf),
        thickness=1.0 if curve.thickness is None else float(curve.thickness),
        xrf_bkg=0.0 if curve.xrf_bkg is None else float(curve.xrf_bkg),
        metadata_extra=extra,
    )
