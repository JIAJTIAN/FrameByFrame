"""Per-raw-file 1-D curves written online and reused by the offline queue.

The online reducer integrates every detector file as it arrives and appends one
row per file to ``Extracted/<experiment>/<detector folder>/*_frames_1d.h5``.
The offline reducer later looks a raw file up by name and size and, when the
calibration fingerprint matches exactly, uses the stored curve instead of
reading and integrating the image again.

What a reused row contains:

* I and sigma exactly as pyFAI returned them (float32); a row whose values are
  not exactly float32 is marked ``exact = False`` and never reused.
* the energy it was integrated at. Like the offline reducer, the online reducer
  holds the integration energy while the Mono_Energy readback jitters by less
  than ``ENERGY_TOLERANCE_PERCENT`` (this also avoids rebuilding pyFAI's lookup
  tables on every frame). Each integration energy has one float64 q grid,
  stored with that energy.
* the measured readback (``raw_energy_kev``), which the offline reducer feeds to
  its own energy stabilizer. If that picks an energy within the tolerance of
  the row's integration energy, the row is reused with q scaled to it (q is
  proportional to E); I and sigma then differ from a fresh integration by at
  most ~2e-4 relative (pyFAI pixel splitting), far below counting noise. When
  both pick the same energy, the reused curve is identical. Larger energy
  differences are integrated from the raw image.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading
from typing import Any, Mapping

import h5py
import numpy as np


FRAME_CURVES_SUFFIX = "_frames_1d.h5"
FRAME_CURVES_GROUP = "entry/frames_1d"

_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def curve_file_lock(path: str | Path) -> threading.Lock:
    """Lock for one frames_1d file, shared by the writer and readers in this process.

    The online reducer appends from its engine thread while the window reads earlier
    rows of the same live file back for a plot; HDF5 refuses to open a file for
    append while this process holds it open read-only, and that row would be lost.
    """
    key = os.path.normcase(os.path.abspath(str(path)))
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.Lock())
INTEGRATION_METHOD = "aswaxs_sequence.integrate_image_with_counting_error;pyFAI.integrate1d;poisson;v1"
# Same as the offline reducer's default --delta-energy-percent.
ENERGY_TOLERANCE_PERCENT = 1e-3
FINGERPRINT_KEYS = ("poni_sha256", "mask_sha256", "npt", "unit", "monitor_key", "dataset_path", "method")


def frame_curve_dir_for_raw(raw_path: str | Path) -> Path:
    """``<beamtime>/<experiment>/<detector>/x.h5`` -> ``<beamtime>/Extracted/<experiment>/<detector>``."""
    raw = Path(raw_path)
    detector_dir = raw.parent
    experiment_dir = detector_dir.parent
    return experiment_dir.parent / "Extracted" / experiment_dir.name / detector_dir.name


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CalibrationFingerprint:
    poni_sha256: str
    mask_sha256: str
    npt: int
    unit: str
    monitor_key: str
    dataset_path: str
    method: str = INTEGRATION_METHOD

    @classmethod
    def from_files(
        cls, poni: str | Path, mask: str | Path, npt: int, unit: str, monitor_key: str, dataset_path: str
    ) -> "CalibrationFingerprint":
        return cls(_sha256(poni), _sha256(mask), int(npt), str(unit), str(monitor_key), str(dataset_path))

    def as_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in FINGERPRINT_KEYS}

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> "CalibrationFingerprint | None":
        try:
            values = {key: attrs[key] for key in FINGERPRINT_KEYS}
        except KeyError:
            return None
        values = {key: value.decode() if isinstance(value, bytes) else value for key, value in values.items()}
        return cls(
            str(values["poni_sha256"]),
            str(values["mask_sha256"]),
            int(values["npt"]),
            str(values["unit"]),
            str(values["monitor_key"]),
            str(values["dataset_path"]),
            str(values["method"]),
        )


def energies_match(first: float | None, second: float | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return first == second or abs(first - second) <= abs(second) * ENERGY_TOLERANCE_PERCENT / 100.0


@dataclass(frozen=True)
class FrameCurveRow:
    q_grid: np.ndarray
    q_grid_energy_kev: float | None
    intensity: np.ndarray
    sigma: np.ndarray
    raw_energy_kev: float | None
    monitor_value: float
    image_shape: tuple[int, int]

    def q_at(self, energy_kev: float | None) -> np.ndarray:
        """q grid for *energy_kev* (exact when it is the grid's own energy)."""
        if energy_kev is None or self.q_grid_energy_kev is None or energy_kev == self.q_grid_energy_kev:
            return self.q_grid
        return self.q_grid * (energy_kev / self.q_grid_energy_kev)


def _float32_exact(values: np.ndarray) -> bool:
    values = np.asarray(values, dtype=float)
    return bool(np.array_equal(values.astype(np.float32).astype(float), values, equal_nan=True))


class FrameCurveWriter:
    """Append one row per raw file; the file is opened only for each append."""

    def __init__(self, path: str | Path, fingerprint: CalibrationFingerprint, attrs: Mapping[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.fingerprint = fingerprint
        self.attrs = dict(attrs or {})
        self.rows = 0
        self._grid_energy: float | None = None
        self._grid_size = -1
        self._grid_index = -1

    def append(
        self,
        *,
        source_path: str | Path,
        source_size: int,
        raw_energy_kev: float | None,
        energy_kev: float | None,
        monitor_value: float,
        q: np.ndarray,
        intensity: np.ndarray,
        sigma: np.ndarray,
        image_shape: tuple[int, ...],
    ) -> None:
        """*raw_energy_kev* is the readback; *energy_kev* the energy the integrator used."""
        q = np.asarray(q, dtype=float)
        npt = int(q.size)
        exact = energy_kev is not None and _float32_exact(intensity) and _float32_exact(sigma)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with curve_file_lock(self.path), h5py.File(self.path, "a") as handle:
            group = handle.get(FRAME_CURVES_GROUP)
            if group is None:
                group = self._create(handle, npt)
            if self._grid_index < 0 or npt != self._grid_size or energy_kev != self._grid_energy:
                grids = group["q_grids"]
                grid_energies = group["q_grid_energy_kev"]
                grids.resize(grids.shape[0] + 1, axis=0)
                grid_energies.resize(grids.shape[0], axis=0)
                grids[-1] = q
                grid_energies[-1] = np.nan if energy_kev is None else float(energy_kev)
                self._grid_energy, self._grid_size, self._grid_index = energy_kev, npt, grids.shape[0] - 1
            row = group["source_name"].shape[0]
            for name in ("source_name", "source_path", "source_size", "raw_energy_kev", "monitor_value", "q_index", "exact", "image_shape", "I", "sigma"):
                group[name].resize(row + 1, axis=0)
            group["source_name"][row] = Path(source_path).name
            group["source_path"][row] = str(source_path)
            group["source_size"][row] = int(source_size)
            group["raw_energy_kev"][row] = np.nan if raw_energy_kev is None else float(raw_energy_kev)
            group["monitor_value"][row] = float(monitor_value)
            group["q_index"][row] = self._grid_index
            group["exact"][row] = exact
            group["image_shape"][row] = tuple(int(part) for part in image_shape[-2:])
            group["I"][row] = np.asarray(intensity, dtype=np.float32)
            group["sigma"][row] = np.asarray(sigma, dtype=np.float32)
            group.attrs["rows"] = row + 1
        self.rows += 1

    def _create(self, handle: h5py.File, npt: int) -> h5py.Group:
        entry = handle.require_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        group = handle.create_group(FRAME_CURVES_GROUP)
        group.attrs["NX_class"] = "NXcollection"
        group.attrs["description"] = (
            "Online per-raw-file azimuthal averages (not monitor-normalized). "
            "Rows are reused by the offline queue when the calibration fingerprint matches."
        )
        for key, value in self.fingerprint.as_dict().items():
            group.attrs[key] = value
        for key, value in self.attrs.items():
            group.attrs[key] = "unknown" if value is None else value
        text = h5py.string_dtype("utf-8")
        group.attrs["energy_tolerance_percent"] = ENERGY_TOLERANCE_PERCENT
        group.create_dataset("q_grids", shape=(0, npt), maxshape=(None, npt), dtype=np.float64, chunks=(1, npt))
        group.create_dataset("q_grid_energy_kev", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(64,))
        group.create_dataset("I", shape=(0, npt), maxshape=(None, npt), dtype=np.float32, chunks=(16, npt))
        group.create_dataset("sigma", shape=(0, npt), maxshape=(None, npt), dtype=np.float32, chunks=(16, npt))
        group.create_dataset("image_shape", shape=(0, 2), maxshape=(None, 2), dtype=np.int32, chunks=(256, 2))
        for name, dtype in (
            ("source_name", text),
            ("source_path", text),
            ("source_size", np.int64),
            ("raw_energy_kev", np.float64),
            ("monitor_value", np.float64),
            ("q_index", np.int32),
            ("exact", np.bool_),
        ):
            group.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(256,))
        return group


class FrameCurveLookup:
    """Find online rows for raw files, reading only files whose fingerprint matches."""

    def __init__(self, fingerprint: CalibrationFingerprint) -> None:
        self.fingerprint = fingerprint
        self._scanned: set[Path] = set()
        self._index: dict[tuple[str, int], tuple[Path, int]] = {}

    def get(self, raw_path: str | Path) -> FrameCurveRow | None:
        raw = Path(raw_path)
        directory = frame_curve_dir_for_raw(raw)
        if directory not in self._scanned:
            self._scan(directory)
        try:
            key = (raw.name.lower(), int(os.stat(raw).st_size))
        except OSError:
            return None
        hit = self._index.get(key)
        return None if hit is None else self._read(*hit)

    def _scan(self, directory: Path) -> None:
        self._scanned.add(directory)
        if not directory.is_dir():
            return
        for path in sorted(directory.glob(f"*{FRAME_CURVES_SUFFIX}"), key=lambda p: p.stat().st_mtime):
            try:
                with h5py.File(path, "r") as handle:
                    group = handle.get(FRAME_CURVES_GROUP)
                    if group is None or CalibrationFingerprint.from_attrs(group.attrs) != self.fingerprint:
                        continue
                    names = group["source_name"].asstr()[()]
                    sizes = group["source_size"][()]
                    exact = group["exact"][()]
            except (OSError, KeyError):
                continue
            for row, (name, size, ok) in enumerate(zip(names, sizes, exact)):
                if ok:
                    self._index[(str(name).lower(), int(size))] = (path, row)

    @staticmethod
    def _read(path: Path, row: int) -> FrameCurveRow | None:
        try:
            with h5py.File(path, "r") as handle:
                group = handle[FRAME_CURVES_GROUP]
                grid = int(group["q_index"][row])
                energy = float(group["raw_energy_kev"][row])
                grid_energy = float(group["q_grid_energy_kev"][grid])
                return FrameCurveRow(
                    q_grid=np.asarray(group["q_grids"][grid], dtype=float),
                    q_grid_energy_kev=grid_energy if np.isfinite(grid_energy) else None,
                    intensity=np.asarray(group["I"][row], dtype=float),
                    sigma=np.asarray(group["sigma"][row], dtype=float),
                    raw_energy_kev=energy if np.isfinite(energy) else None,
                    monitor_value=float(group["monitor_value"][row]),
                    image_shape=tuple(int(v) for v in group["image_shape"][row]),
                )
        except (OSError, KeyError, IndexError):
            return None


_LOOKUPS: dict[tuple[str, ...], FrameCurveLookup | None] = {}


def frame_curve_lookup_for_args(args: Any, monitor_key: str) -> FrameCurveLookup | None:
    """Process-wide lookup for one calibration; None when reuse is off or files are missing."""
    if not getattr(args, "reuse_online_curves", True):
        return None
    poni = str(Path(args.poni).expanduser().resolve())
    mask = str(Path(args.mask).expanduser().resolve())
    key = (poni, mask, str(args.npt), str(args.unit), str(monitor_key), str(args.dataset_path))
    if key not in _LOOKUPS:
        try:
            fingerprint = CalibrationFingerprint.from_files(poni, mask, args.npt, args.unit, monitor_key, args.dataset_path)
        except OSError:
            _LOOKUPS[key] = None
        else:
            _LOOKUPS[key] = FrameCurveLookup(fingerprint)
    return _LOOKUPS[key]
