"""Raw detector frames as curves: integrated with the online PONI/mask, cached on this PC.

The order for one raw file:

1. a matching row of a ``*_frames_1d.h5`` file (same file name and size) in the
   standard ``Extracted/<experiment>/<detector>/`` folder: the online reducer
   already integrated it;
2. this PC's cache (``%LOCALAPPDATA%/FrameByFrame/frames_1d_cache``), keyed by the
   raw file (path, size, modification time) and the calibration fingerprint;
3. integration exactly as the online reducer does it, written to the cache.

Raw files are only read (``h5py.File(path, "r")``). Nothing is written next to
the data.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction.frame_curves import (
    FRAME_CURVES_GROUP,
    CalibrationFingerprint,
    FrameCurveWriter,
    curve_file_lock,
    energies_match,
    frame_curve_dir_for_raw,
)
from aswaxs_live.tools.online_reducer.session import pair_key
from aswaxs_live.tools.viewer.curves import LEVEL_MONITOR, ViewCurve, kind_for_detector
from aswaxs_live.workflows.task import default_monitor_key

ONLINE_UNIT = "q_A^-1"
RAW_DATASET_PATH = "entry/data/data"
DEFAULT_NPT = 1000
DETECTOR_TOKENS = {
    "Pil300K": re.compile(r"(?<![a-z])(?:pil300k|saxs)(?![a-z])"),
    "Eig1M": re.compile(r"(?<![a-z])(?:eig1m|eiger|waxs)(?![a-z])"),
}
PARTNER = {"Pil300K": "Eig1M", "Eig1M": "Pil300K"}


class RawCalibrationError(ValueError):
    """The raw frame cannot be integrated with the calibration at hand."""


def default_cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "FrameByFrame" / "frames_1d_cache"


def detector_for_raw(
    path: Path, image_shape: tuple[int, ...] | None = None, shapes: dict[str, tuple[int, ...]] | None = None
) -> str | None:
    """Pil300K / Eig1M from the detector folder, then the file name (whole words); else the image size.

    Folder names like ``Er_ASAXS`` or ``FC_ASWAXS`` are not detectors: only a folder named exactly
    after a detector counts, the nearest one first.
    """
    path = Path(path)
    for part in reversed(path.parent.parts[-2:]):
        for detector in DETECTOR_TOKENS:
            if part.lower() == detector.lower():
                return detector
    stem = path.stem.lower()
    found = [detector for detector, pattern in DETECTOR_TOKENS.items() if pattern.search(stem)]
    if len(found) == 1:
        return found[0]
    if image_shape is not None and shapes:
        matches = [detector for detector, shape in shapes.items() if tuple(shape) == tuple(image_shape[-2:])]
        if len(matches) == 1:
            return matches[0]
    return None


def _partner_exists(path: Path, detector: str) -> bool:
    partner_dir = path.parent.parent / PARTNER.get(detector, "")
    if not partner_dir.is_dir():
        return False
    if (partner_dir / path.name).exists():
        return True
    key = pair_key(str(path))
    return any(pair_key(str(other)) == key for other in partner_dir.glob("*.h5"))


def monitor_for_raw(path: Path, detector: str) -> str:
    """The beam-stop rule (6.21.1): SAXS+WAXS measurements use SPDS for both detectors."""
    if _partner_exists(Path(path), detector):
        return "SPDS"
    return default_monitor_key("eig1m" if detector == "Eig1M" else "pil300k")


def raw_image_shape(path: Path, dataset_path: str = RAW_DATASET_PATH) -> tuple[int, ...]:
    with h5py.File(path, "r") as handle:
        return tuple(int(part) for part in handle[dataset_path].shape[-2:])


def read_raw_image(path: Path, dataset_path: str = RAW_DATASET_PATH) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        data = handle[dataset_path]
        image = data[()] if data.ndim == 2 else data[(0,) * (data.ndim - 2)]
    return np.asarray(image)


@dataclass
class _Calibration:
    integrator: object
    mask: np.ndarray
    poni: str
    mask_path: str
    energy_kev: float | None = None
    stamp: tuple | None = None  # (mtime_ns, size) of the PONI and mask when they were loaded


def _file_stamp(*paths: str) -> tuple | None:
    try:
        return tuple((info.st_mtime_ns, info.st_size) for info in (Path(path).stat() for path in paths))
    except OSError:
        return None


class RawFrameReducer:
    """Curves of raw frames; *calibrations* maps detector -> (PONI, mask)."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        calibrations: dict[str, tuple[str, str]] | None = None,
        *,
        npt: int = DEFAULT_NPT,
        dataset_path: str = RAW_DATASET_PATH,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.calibrations: dict[str, tuple[str, str]] = {
            key: (str(poni), str(mask)) for key, (poni, mask) in (calibrations or {}).items() if poni and mask
        }
        self.npt = int(npt)
        self.dataset_path = dataset_path
        self.last_source = ""
        self._loaded: dict[str, _Calibration] = {}
        self._core = None

    # ---- calibration --------------------------------------------------------

    def core(self):
        if self._core is None:
            from aswaxs_live.tools.online_reducer.engine import ensure_v6_importable

            ensure_v6_importable(None)
            from aswaxs_live.reduction import aswaxs_sequence

            self._core = aswaxs_sequence
        return self._core

    def set_calibration(self, detector: str, poni: str, mask: str) -> None:
        self.calibrations[detector] = (str(poni), str(mask))
        self._loaded.pop(detector, None)

    def _calibration(self, detector: str) -> _Calibration:
        poni, mask = self.calibrations[detector]
        stamp = _file_stamp(poni, mask)
        loaded = self._loaded.get(detector)
        if loaded is not None and (stamp is None or loaded.stamp != stamp):
            loaded = None  # the PONI or mask was saved again in place: the cache key already says so
        if loaded is None:
            core = self.core()
            loaded = self._loaded[detector] = _Calibration(
                integrator=core.load_poni(str(Path(poni).expanduser().resolve())),
                mask=core._load_mask(Path(mask).expanduser().resolve()),
                poni=poni,
                mask_path=mask,
                stamp=stamp,
            )
        return loaded

    def mask_for(self, detector: str) -> np.ndarray | None:
        try:
            return self._calibration(detector).mask if detector in self.calibrations else None
        except Exception:  # noqa: BLE001 - a bad mask file shows as a calibration problem
            return None

    def calibration_problem(self, detector: str, image_shape: tuple[int, ...]) -> str | None:
        """Why *detector*'s calibration cannot integrate an image of *image_shape*; None when it can."""
        if detector not in self.calibrations:
            return f"no PONI/mask for {detector} in the online setup"
        poni, mask = self.calibrations[detector]
        for name, path in (("PONI", poni), ("mask", mask)):
            if not Path(path).is_file():
                return f"{detector} {name} file not found: {path}"
        try:
            calibration = self._calibration(detector)
        except Exception as exc:  # noqa: BLE001
            return f"cannot load the {detector} PONI/mask: {exc}"
        if tuple(calibration.mask.shape) != tuple(image_shape[-2:]):
            mask_size = "x".join(str(part) for part in calibration.mask.shape)
            image_size = "x".join(str(part) for part in image_shape[-2:])
            return f"the {detector} mask is {mask_size} pixels but the image is {image_size}"
        return None

    def fingerprint(self, detector: str, monitor: str) -> CalibrationFingerprint:
        poni, mask = self.calibrations[detector]
        return CalibrationFingerprint.from_files(poni, mask, self.npt, ONLINE_UNIT, monitor, self.dataset_path)

    # ---- curves -------------------------------------------------------------

    def detector(self, path: Path) -> str | None:
        shapes = {}
        for key in self.calibrations:
            mask = self.mask_for(key)
            if mask is not None:
                shapes[key] = tuple(mask.shape)
        found = detector_for_raw(path)
        if found is None and shapes:
            found = detector_for_raw(path, raw_image_shape(path, self.dataset_path), shapes)
        return found

    def reduce(self, path: str | Path, detector: str | None = None) -> ViewCurve:
        path = Path(os.path.abspath(Path(path)))
        detector = detector or self.detector(path)
        if detector is None:
            raise RawCalibrationError(f"cannot tell whether {path.name} is a SAXS or WAXS frame")
        row = self._frames_1d_row(path)
        if row is not None:
            self.last_source = "frames_1d"
            return self._curve(path, detector, *row)
        monitor = monitor_for_raw(path, detector)
        problem = self.calibration_problem(detector, raw_image_shape(path, self.dataset_path))
        if problem:
            raise RawCalibrationError(problem)
        cache_path = self._cache_path(path, detector, monitor)
        if cache_path.is_file():
            row = self._read_row(cache_path, 0)
            if row is not None:
                self.last_source = "cache"
                return self._curve(path, detector, *row)
        self.last_source = "integrated"
        return self._curve(path, detector, *self._integrate(path, detector, monitor, cache_path))

    def _cache_path(self, path: Path, detector: str, monitor: str) -> Path:
        info = path.stat()
        key = "|".join(
            [os.path.normcase(str(path)), str(info.st_size), str(info.st_mtime_ns),
             *(str(value) for value in self.fingerprint(detector, monitor).as_dict().values())]
        )
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / detector / f"{path.stem}_{digest}_frames_1d.h5"

    def _frames_1d_row(self, path: Path):
        folder = frame_curve_dir_for_raw(path)
        if not folder.is_dir():
            return None
        size = path.stat().st_size
        for plan in sorted(folder.glob("*_frames_1d.h5")):
            try:
                # The live engine may be appending to this file: same lock as its writer.
                with curve_file_lock(plan), h5py.File(plan, "r") as handle:
                    group = handle.get(FRAME_CURVES_GROUP)
                    if group is None:
                        continue
                    names = [name.decode() if isinstance(name, bytes) else str(name) for name in group["source_name"][()]]
                    sizes = np.asarray(group["source_size"][()])
                    for number, (name, row_size) in enumerate(zip(names, sizes)):
                        if name == path.name and int(row_size) == size:
                            return self._read_group_row(group, number)
            except OSError:
                continue
        return None

    def _read_row(self, plan: Path, number: int):
        try:
            with curve_file_lock(plan), h5py.File(plan, "r") as handle:
                group = handle.get(FRAME_CURVES_GROUP)
                return None if group is None else self._read_group_row(group, number)
        except OSError:
            return None

    @staticmethod
    def _read_group_row(group: h5py.Group, number: int):
        q = np.asarray(group["q_grids"][int(group["q_index"][number])], dtype=float)
        intensity = np.asarray(group["I"][number], dtype=float)
        sigma = np.asarray(group["sigma"][number], dtype=float)
        monitor = float(group["monitor_value"][number])
        energy = float(group["raw_energy_kev"][number])
        return q, intensity, sigma, monitor, (energy if np.isfinite(energy) else None)

    def _integrate(self, path: Path, detector: str, monitor_key: str, cache_path: Path):
        core = self.core()
        calibration = self._calibration(detector)
        raw_energy_kev, image, monitor_value, _ = core.read_frame_inputs(path, self.dataset_path, monitor_key)
        if monitor_value is None:
            raise RawCalibrationError(f"monitor {monitor_key} not found in {path.name}")
        if monitor_value == 0:
            raise RawCalibrationError(f"monitor {monitor_key} is zero in {path.name}")
        if raw_energy_kev is not None and not energies_match(raw_energy_kev, calibration.energy_kev):
            calibration.integrator.wavelength = core.energy_kev_to_wavelength_m(raw_energy_kev)
            calibration.energy_kev = raw_energy_kev
        integration_energy = calibration.energy_kev if raw_energy_kev is not None else None
        q, intensity, sigma = core.integrate_image_with_counting_error(
            calibration.integrator, image, calibration.mask, self.npt, ONLINE_UNIT
        )
        try:
            writer = FrameCurveWriter(
                cache_path,
                self.fingerprint(detector, monitor_key),
                {"detector": detector, "poni_file": calibration.poni, "mask_file": calibration.mask_path,
                 "written_by": "FrameByFrame Viewer (local cache)"},
            )
            writer.append(
                source_path=path, source_size=path.stat().st_size, raw_energy_kev=raw_energy_kev,
                energy_kev=integration_energy, monitor_value=float(monitor_value), q=q, intensity=intensity,
                sigma=sigma, image_shape=image.shape,
            )
        except OSError:
            pass  # an unwritable cache costs a second integration later, not this curve
        return (np.asarray(q, dtype=float), np.asarray(intensity, dtype=float), np.asarray(sigma, dtype=float),
                float(monitor_value), raw_energy_kev)

    @staticmethod
    def _curve(path: Path, detector: str, q, intensity, sigma, monitor: float, energy: float | None) -> ViewCurve:
        scale = monitor if np.isfinite(monitor) and monitor != 0 else 1.0
        return ViewCurve(
            label=f"{detector} | {path.name}",
            q=np.asarray(q, dtype=float),
            intensity=np.asarray(intensity, dtype=float) / scale,
            sigma=np.asarray(sigma, dtype=float) / abs(scale),
            kind=kind_for_detector(detector),
            level=LEVEL_MONITOR,
            energy_kev=energy,
            origin="raw",
            source_path=str(path),
        )
