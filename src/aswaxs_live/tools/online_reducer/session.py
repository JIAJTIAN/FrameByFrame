from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PureWindowsPath
import re

import h5py
import numpy as np

from aswaxs_live.reduction.frame_curves import FRAME_CURVES_GROUP, FRAME_CURVES_SUFFIX, curve_file_lock
from aswaxs_live.reduction.frame_qc import FrameSeries


HISTORY_NAME = "online_reducer_history.json"
# The history list names files only; the curves stay in the frames_1d files.
HISTORY_LIMIT = 2000
# Saved curves kept in RAM per detector (newest first); older ones are read back
# from their frames_1d file when plotted. 1000 curves of npt 1000 is ~8 MB.
LOADED_CURVE_LIMIT = 1000


def curve_file_label(source_path: str, detector: str) -> str:
    """Raw file name, prefixed with the detector only when the name lacks it."""
    name = PureWindowsPath(source_path).name or detector
    return name if detector.lower() in name.lower() else f"{detector} | {name}"


_DETECTOR_TOKENS = re.compile(r"pil300k|eig1m|saxs|waxs", re.IGNORECASE)


def pair_key(source_path: str) -> str:
    """Key shared by the SAXS and WAXS files of one exposure.

    Beamline files from both detectors carry the same name in different
    detector folders (``.../Pil300K/X_S_0140_0001.h5`` and
    ``.../Eig1M/X_S_0140_0001.h5``); names that embed the detector
    (``Pil300K_Sim_0001.h5``) match once the detector token is removed.
    """
    return _DETECTOR_TOKENS.sub("", PureWindowsPath(source_path).name).lower()


def plan_key(experiment: str, scan_id: str, run_id: str = "") -> str:
    """Key shared by the SAXS and WAXS files of one Bluesky plan.

    Both detectors get the same scan id from the plan's start document. Files
    reduced before any start document (no scan id) are grouped per reducer run.
    """
    return f"{experiment}|S{scan_id}" if scan_id else f"{experiment}|run {run_id}"


def plan_label(experiment: str, scan_id: str) -> str:
    """Browser text of a plan; the scan number goes last so a narrow column keeps it."""
    experiment = experiment or "Online experiment"
    return f"{experiment} \u00b7 S{scan_id}" if scan_id else f"{experiment} \u00b7 no scan id"


@dataclass(eq=False)
class OnlineCurveRecord:
    """One reduced raw file; q / intensity / sigma may live only in its frames_1d row.

    Intensity and sigma are monitor-normalized (I / monitor, sigma / |monitor|).
    Records of earlier plans keep only where their row is
    (``frames_1d_path``, ``frames_1d_row``); :meth:`OnlineCurveStore.ensure_loaded`
    reads the arrays back when they are plotted.
    """

    experiment_title: str
    experiment_uid: str
    detector: str
    sequence_index: int
    energy_index: int
    group_index: int
    frame_index: int
    energy_kev: float
    monitor_value: float
    source_path: str
    q: np.ndarray | None = None
    intensity: np.ndarray | None = None
    sigma: np.ndarray | None = None
    plan_key: str = ""
    scan_id: str = ""
    frames_1d_path: str = ""
    frames_1d_row: int = -1

    @property
    def label(self) -> str:
        energy = f" | {self.energy_kev:.4f} keV" if np.isfinite(self.energy_kev) else ""
        return f"{curve_file_label(self.source_path, self.detector)}{energy}"

    @property
    def loaded(self) -> bool:
        return self.intensity is not None

    @property
    def on_disk(self) -> bool:
        return bool(self.frames_1d_path) and self.frames_1d_row >= 0

    def release(self) -> bool:
        """Drop the arrays when they can be read back from the frames_1d file."""
        if not self.on_disk or not self.loaded:
            return False
        self.q = self.intensity = self.sigma = None
        return True


class OnlineCurveStore:
    """Catalog of reduced 1-D frames: the live plan in RAM, earlier plans on disk."""

    def __init__(self) -> None:
        self.records: list[OnlineCurveRecord] = []
        self._q_grids: dict[tuple[str, int, int], list[np.ndarray]] = {}
        self._disk_q: dict[tuple[str, int], np.ndarray] = {}

    def clear(self) -> None:
        self.records.clear()
        self._q_grids.clear()
        self._disk_q.clear()

    def add_payload(self, payload: dict[str, object]) -> OnlineCurveRecord:
        detector = str(payload["detector"])
        energy_index = int(payload["energy_index"])
        q = self._shared_q(detector, energy_index, np.asarray(payload["q"], dtype=np.float32))
        experiment = str(payload.get("experiment_title", "Online experiment"))
        scan_id = str(payload.get("scan_id", "") or "")
        record = OnlineCurveRecord(
            experiment_title=experiment,
            experiment_uid=str(payload.get("experiment_uid", "")),
            detector=detector,
            sequence_index=int(payload["sequence_index"]),
            energy_index=energy_index,
            group_index=int(payload["group_index"]),
            frame_index=int(payload["frame_index"]),
            energy_kev=float(payload.get("energy_kev", np.nan)),
            monitor_value=float(payload.get("monitor_value", np.nan)),
            source_path=str(payload.get("source_path", "")),
            q=q,
            intensity=np.asarray(payload["intensity"], dtype=np.float32),
            sigma=np.asarray(payload["sigma"], dtype=np.float32),
            plan_key=plan_key(experiment, scan_id, str(payload.get("run_id", ""))),
            scan_id=scan_id,
            frames_1d_path=str(payload.get("frames_1d_path", "") or ""),
            frames_1d_row=int(payload.get("frames_1d_row", -1)),
        )
        self.records.append(record)
        return record

    def add_plan_file(self, plan: "PlanFile") -> list[int]:
        """Add the rows of a saved plan without reading their curves; returns the new indices."""
        first = len(self.records)
        key = plan.key
        for row, (source, energy, monitor) in enumerate(zip(plan.source_paths, plan.energies_kev, plan.monitors)):
            self.records.append(
                OnlineCurveRecord(
                    experiment_title=plan.experiment,
                    experiment_uid="",
                    detector=plan.detector,
                    sequence_index=row + 1,
                    energy_index=1,
                    group_index=row + 1,
                    frame_index=1,
                    energy_kev=float(energy),
                    monitor_value=float(monitor),
                    source_path=str(source),
                    plan_key=key,
                    scan_id=plan.scan_id,
                    frames_1d_path=plan.path,
                    frames_1d_row=row,
                )
            )
        return list(range(first, len(self.records)))

    def remove_plans(self, keys: set[str]) -> None:
        self.records = [record for record in self.records if record.plan_key not in keys]

    def release_detector(self, detector: str, keep_plan: str | None = None) -> int:
        """Free the arrays of *detector*'s saved curves outside *keep_plan*; returns how many."""
        released = sum(
            record.release()
            for record in self.records
            if record.detector == detector and record.plan_key != keep_plan
        )
        if released:
            self._q_grids = {key: value for key, value in self._q_grids.items() if key[0] != detector}
        return released

    def trim_loaded(self, limit: int = LOADED_CURVE_LIMIT, keep: set[int] | frozenset[int] = frozenset()) -> int:
        """Keep at most *limit* saved curves per detector in RAM (the newest); returns how many were freed.

        Curves in *keep* (on screen) and curves not saved to a frames_1d file stay. A long
        plan otherwise held every curve it reduced (an overnight 1 Hz plan: ~1.4 GB).
        """
        kept: dict[str, int] = {}
        released = 0
        for index in range(len(self.records) - 1, -1, -1):
            record = self.records[index]
            if not record.loaded:
                continue
            if index in keep or not record.on_disk:
                continue
            count = kept.get(record.detector, 0)
            if count < limit:
                kept[record.detector] = count + 1
            elif record.release():
                released += 1
        return released

    def loaded_count(self) -> int:
        return sum(record.loaded for record in self.records)

    def clear_detector(self, detector: str) -> None:
        """Drop one detector's records; the other detector's curves stay."""
        self.records = [record for record in self.records if record.detector != detector]
        for key in [key for key in self._q_grids if key[0] == detector]:
            del self._q_grids[key]

    def ensure_loaded(self, indices: list[int]) -> None:
        """Read the curves of *indices* that are only on disk, one file open per frames_1d file."""
        by_file: dict[str, list[OnlineCurveRecord]] = {}
        for index in indices:
            record = self.records[index]
            if not record.loaded:
                if not record.on_disk:
                    raise ValueError(f"No saved curve for {record.source_path}.")
                by_file.setdefault(record.frames_1d_path, []).append(record)
        for path, records in by_file.items():
            records.sort(key=lambda record: record.frames_1d_row)
            rows = sorted({record.frames_1d_row for record in records})
            try:
                # The live plan's file is being appended to by the engine thread.
                with curve_file_lock(path), h5py.File(path, "r") as handle:
                    group = handle[FRAME_CURVES_GROUP]
                    intensity = np.asarray(group["I"][rows], dtype=np.float64)
                    sigma = np.asarray(group["sigma"][rows], dtype=np.float64)
                    q_index = np.asarray(group["q_index"][rows], dtype=int)
                    for grid in set(q_index.tolist()) - {key[1] for key in self._disk_q if key[0] == path}:
                        q = np.asarray(group["q_grids"][grid], dtype=np.float32)
                        q.setflags(write=False)
                        self._disk_q[(path, grid)] = q
            except (OSError, KeyError, IndexError) as exc:
                raise ValueError(f"Cannot read saved curves from {path}: {exc}") from exc
            position = {row: number for number, row in enumerate(rows)}
            for record in records:
                number = position[record.frames_1d_row]
                monitor = record.monitor_value if np.isfinite(record.monitor_value) and record.monitor_value != 0 else 1.0
                record.q = self._disk_q[(path, int(q_index[number]))]
                record.intensity = np.asarray(intensity[number] / monitor, dtype=np.float32)
                record.sigma = np.asarray(sigma[number] / abs(monitor), dtype=np.float32)

    def partner_index(self, index: int) -> int | None:
        """Newest record from the other detector with the same file key, if reduced yet."""
        record = self.records[index]
        key = pair_key(record.source_path)
        for other in range(len(self.records) - 1, -1, -1):
            candidate = self.records[other]
            if candidate.detector != record.detector and pair_key(candidate.source_path) == key:
                return other
        return None

    def _shared_q(self, detector: str, energy_index: int, q: np.ndarray) -> np.ndarray:
        key = (detector, energy_index, q.size)
        candidates = self._q_grids.setdefault(key, [])
        for existing in candidates:
            if np.allclose(existing, q, rtol=1e-6, atol=1e-12, equal_nan=True):
                return existing
        q.setflags(write=False)
        candidates.append(q)
        return q

    def frame_series(self, indices: list[int]) -> tuple[str, FrameSeries]:
        if len(indices) < 2:
            raise ValueError("Select at least two reduced curves for frame-stability QC.")
        records = [self.records[index] for index in indices]
        if len({record.detector for record in records}) == 1:
            self.ensure_loaded(indices)
        detector_keys = {record.detector for record in records}
        if len(detector_keys) != 1:
            raise ValueError("QC curves must come from the same detector (cannot mix SAXS and WAXS).")
        records.sort(key=lambda record: record.sequence_index)
        detector = next(iter(detector_keys))
        label = f"{records[0].experiment_title} | {detector} | online selection ({len(records)} frames)"
        # Per-group frame_index is always 1 for online data (num_frames=1).
        # Use sequential position in this selection so QC axes are meaningful.
        sequential_frame_index = np.arange(1, len(records) + 1, dtype=int)
        series = FrameSeries(
            q=np.stack([record.q for record in records]),
            intensity=np.stack([record.intensity for record in records]),
            sigma=np.stack([record.sigma for record in records]),
            frame_index=sequential_frame_index,
            sequence_index=np.asarray([record.sequence_index for record in records], dtype=int),
            energy_index=np.asarray([record.energy_index for record in records], dtype=int),
            group_index=np.asarray([record.group_index for record in records], dtype=int),
            energy_kev=np.asarray([record.energy_kev for record in records], dtype=float),
            monitor_value=np.asarray([record.monitor_value for record in records], dtype=float),
            source_path=[record.source_path for record in records],
            existing_status=["online_reduced"] * len(records),
        )
        return label, series


@dataclass(frozen=True)
class PlanFile:
    """What the browser needs from one saved ``*_frames_1d.h5`` (no curves)."""

    path: str
    detector: str
    experiment: str
    scan_id: str
    started_at: str
    source_paths: tuple[str, ...]
    energies_kev: tuple[float, ...]
    monitors: tuple[float, ...]

    @property
    def key(self) -> str:
        return plan_key(self.experiment, self.scan_id, self.started_at or self.path)


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def read_plan_file(path: str | Path) -> PlanFile | None:
    """Metadata and per-row file names of a frames_1d file; None when it is not one."""
    try:
        with h5py.File(path, "r") as handle:
            group = handle.get(FRAME_CURVES_GROUP)
            if group is None:
                return None
            attrs = group.attrs
            rows = int(group["source_path"].shape[0])
            sources = tuple(str(name) for name in group["source_path"].asstr()[:rows])
            energies = tuple(float(value) for value in group["raw_energy_kev"][:rows])
            monitors = tuple(float(value) for value in group["monitor_value"][:rows])
            detector = _text(attrs.get("detector", ""))
            experiment = _text(attrs.get("experiment", ""))
            scan_id = _text(attrs.get("scan_id", ""))
            started_at = _text(attrs.get("started_at", ""))
    except (OSError, KeyError, ValueError):
        return None
    if scan_id == "unknown":
        scan_id = ""
    if not detector or detector == "unknown":
        detector = Path(path).parent.name
    if not experiment or experiment == "unknown":
        experiment = Path(path).parent.parent.name
    return PlanFile(str(path), detector, experiment, scan_id, started_at, sources, energies, monitors)


def file_key(path: str | Path) -> str:
    """One spelling per file: Y:/a/b.h5, Y:\\a\\b.h5 and y:\\A\\B.h5 give the same key on Windows.

    Not resolve(): on a mapped drive that returns the \\\\server\\share form, which the
    file dialog and folder scans never give.
    """
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def find_plan_files(folder: str | Path) -> list[str]:
    """Every ``*_frames_1d.h5`` under *folder* (subfolders included), oldest first."""
    found = [path for path in Path(folder).rglob(f"*{FRAME_CURVES_SUFFIX}") if path.is_file()]
    found.sort(key=lambda path: path.stat().st_mtime)
    return [str(path) for path in found]


class HistoryIndex:
    """The frames_1d files the browser lists, kept across restarts (names only)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = None if path is None else Path(path)
        self._paths: list[str] = []
        if self.path is not None and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._paths = [str(item) for item in data.get("frames_1d_files", []) if isinstance(item, str)]
            except (OSError, ValueError, AttributeError):
                # Keep the unreadable list for the user instead of overwriting it on the next add().
                self._paths = []
                try:
                    self.path.replace(self.path.with_name(self.path.name + ".unreadable"))
                except OSError:
                    pass

    @property
    def paths(self) -> list[str]:
        return list(self._paths)

    def __contains__(self, path: str) -> bool:
        return file_key(path) in {file_key(item) for item in self._paths}

    def add(self, paths: list[str] | tuple[str, ...]) -> bool:
        known = {file_key(item) for item in self._paths}
        new = []
        for path in (str(path) for path in paths if str(path)):
            if file_key(path) not in known:
                known.add(file_key(path))
                new.append(path)
        if not new:
            return False
        self._paths.extend(new)
        del self._paths[: max(0, len(self._paths) - HISTORY_LIMIT)]
        self.save()
        return True

    def remove(self, paths: set[str]) -> None:
        before = len(self._paths)
        keys = {file_key(path) for path in paths}
        self._paths = [path for path in self._paths if file_key(path) not in keys]
        if len(self._paths) != before:
            self.save()

    def clear(self) -> None:
        self._paths = []
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Written whole and swapped in, so a crash mid-write never leaves half a list.
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps({"frames_1d_files": self._paths}, indent=1), encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError:
            pass
