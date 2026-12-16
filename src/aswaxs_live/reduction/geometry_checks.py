"""Checks that catch a calibration (PONI/mask) that does not belong to the data.

Two independent signs:

* Detector position. A PONI file does not record where the detector stood, but
  the calibrant frames saved next to it do (``<poni folder>/<detector>/*.h5``,
  NDAttributes ``WD_*`` for the WAXS detector, ``SD_*`` for the SAXS detector).
  When none of them matches the position recorded in the data, the PONI was
  calibrated somewhere else and the q axis is wrong.
* Stitch factors. Both detectors see the same frames, so the factor that puts
  the WAXS curve onto the SAXS curve is nearly the same for every group. When a
  sample needs a very different factor from its solvent, the two detectors
  disagree on the shape of that sample's curve in the overlap: a wrong q axis
  (PONI) or a mask that hides part of the overlap.

Example (Er_ASWAXS_1, 2026-06): a PONI calibrated with the WAXS detector at
WD_Z=1000 was used for data taken at WD_Z=600; the samples' stitch factors were
4-18x the solvent's and the fitted solvent scale came out 3-13 instead of ~1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


DETECTOR_POSITION_KEYS: dict[str, tuple[str, ...]] = {
    "Pil300K": ("SD_X", "SD_Y", "SD_Z"),
    "Eig1M": ("WD_X", "WD_Y", "WD_Z", "WD_RY"),
}
POSITION_TOLERANCE = 0.5  # motor units (mm, deg)
STITCH_RATIO_LIMIT = 2.0
CALIBRATION_HINT = "maybe check the PONI or mask file"
_FRAMES_READ = 3  # calibrant frames read per folder: first, middle, last


def read_positions(path: Path, keys: Iterable[str]) -> dict[str, float]:
    """Finite scalar NDAttributes *keys* of one raw file (opened read-only); {} if unreadable."""
    import h5py  # pylint: disable=import-outside-toplevel

    values: dict[str, float] = {}
    try:
        with h5py.File(path, "r") as handle:
            attributes = handle.get("entry/instrument/NDAttributes")
            if attributes is None:
                return {}
            for key in keys:
                if key not in attributes:
                    continue
                data = np.asarray(attributes[key][()]).reshape(-1)
                if data.size and np.issubdtype(data.dtype, np.number) and np.isfinite(data[0]):
                    values[key] = float(data[0])
    except (OSError, KeyError, ValueError, TypeError):
        return {}
    return values


def calibration_frames(poni: Path, detector: str) -> list[Path]:
    """Calibrant frames saved with the PONI: first, middle and last .h5 of its detector folder."""
    for folder in (poni.parent / detector, poni.parent):
        try:
            files = sorted(path for path in folder.glob("*.h5") if path.is_file())
        except OSError:
            continue
        if files:
            picks = [files[0], files[len(files) // 2], files[-1]]
            return list(dict.fromkeys(picks))[:_FRAMES_READ]
    return []


def _position_text(values: Mapping[str, float], keys: Iterable[str]) -> str:
    return ", ".join(f"{key}={values[key]:g}" for key in keys if key in values)


def calibration_position_problem(detector: str, poni: str | Path, data_file: str | Path | None) -> str | None:
    """Warning when the PONI's calibrant frames were taken at another detector position; else None.

    None also when it cannot be checked (no calibrant frames next to the PONI, no
    position attributes, unknown detector): this check only speaks when it is sure.
    """
    keys = DETECTOR_POSITION_KEYS.get(detector)
    if not keys or not data_file or not str(poni).strip():
        return None
    poni_path = Path(str(poni).strip()).expanduser()
    data = read_positions(Path(data_file), keys)
    if not data:
        return None
    compared = []
    for frame in calibration_frames(poni_path, detector):
        calibration = read_positions(frame, keys)
        common = [key for key in keys if key in calibration and key in data]
        if not common:
            continue
        if all(abs(calibration[key] - data[key]) <= POSITION_TOLERANCE for key in common):
            return None
        compared.append((frame, calibration, common))
    if not compared:
        return None
    frame, calibration, common = compared[0]
    differing = [key for key in common if abs(calibration[key] - data[key]) > POSITION_TOLERANCE]
    return (
        f"{detector}: {poni_path.name} was calibrated with the detector at {_position_text(calibration, differing)} "
        f"(calibrant frames in {frame.parent}), but the data were taken at {_position_text(data, differing)}. "
        f"The q axis would be wrong: {CALIBRATION_HINT}."
    )


def stitch_ratio_problem(name: str, ratio: float, energies: int = 1) -> str | None:
    """Warning when a sample's WAXS stitch factor is far from its solvent's; else None."""
    if not np.isfinite(ratio) or ratio <= 0:
        return None
    if 1.0 / STITCH_RATIO_LIMIT <= ratio <= STITCH_RATIO_LIMIT:
        return None
    where = f"median of {energies} energies" if energies > 1 else "one energy"
    return (
        f"{name}: its WAXS curve needed a stitch factor {ratio:.3g}x the solvent's ({where}); "
        "the two detectors disagree in their overlap for this sample, so the solvent scale and the "
        f"WAXS part of the result are not reliable: {CALIBRATION_HINT} (or the monitor of each detector)."
    )


def stitch_ratio_problems(
    factors: Mapping[tuple[int, int], float], pairs: Iterable[tuple[str, int, int]]
) -> list[str]:
    """Warnings for the (name, sample group, solvent group) pairs; *factors* maps (energy, group) -> factor."""
    problems = []
    energies = sorted({energy for energy, _group in factors})
    for name, sample_group, solvent_group in pairs:
        ratios = []
        for energy in energies:
            sample = factors.get((energy, int(sample_group)))
            solvent = factors.get((energy, int(solvent_group)))
            if sample and solvent and np.isfinite(sample) and np.isfinite(solvent) and sample > 0 and solvent > 0:
                ratios.append(sample / solvent)
        if ratios:
            problem = stitch_ratio_problem(name, float(np.median(ratios)), len(ratios))
            if problem:
                problems.append(problem)
    return problems
