"""Online 1-D reduction: integrate each detector file, show it, append it, forget it.

Nothing is kept on disk except one ``*_frames_1d.h5`` per plan and detector in
``Extracted/<experiment>/<detector folder>/``: one appended row per raw file,
written with the same integration the offline queue uses, so the offline queue
can reuse those rows instead of integrating the raw images again
(see :mod:`aswaxs_live.reduction.frame_curves`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from aswaxs_live.app.qt import QtCore, Signal, Slot

from aswaxs_live.reduction.analysis_h5 import write_task_record
from aswaxs_live.reduction.frame_curves import (
    FRAME_CURVES_SUFFIX,
    CalibrationFingerprint,
    FrameCurveWriter,
    energies_match,
    frame_curve_dir_for_raw,
)

from .config import OnlineConfig


# Root of a source checkout (only meaningful when running from a clone).
DEFAULT_V6_ROOT = Path(__file__).resolve().parents[4]
ONLINE_UNIT = "q_A^-1"
READY_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4)
# An Eiger gap pixel (uint32 max, 4294967295) after the reader's float32 conversion.
GAP_PIXEL_FLOAT = float(np.float32(np.iinfo(np.uint32).max))
_REDUCTION_MODULE = "aswaxs_live.reduction.aswaxs_sequence"


def ensure_v6_importable(v6_root: Path | None = None) -> Path:
    """Make sure the offline integration code can be imported; return the folder holding ``aswaxs_live``.

    The online reducer lives inside the same package as that code, so it is
    normally importable already, from a clone or from a pip install. Only when
    it is not (an unusual sys.path) is *v6_root*/src (default: the clone root)
    added to sys.path.
    """
    spec = importlib.util.find_spec(_REDUCTION_MODULE)
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[2]
    src = (v6_root or DEFAULT_V6_ROOT).resolve() / "src"
    if not (src / "aswaxs_live" / "reduction" / "aswaxs_sequence.py").is_file():
        raise FileNotFoundError(
            f"The FrameByFrame reduction code ({_REDUCTION_MODULE}) could not be imported "
            f"and was not found under {src}. Reinstall FrameByFrame."
        )
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return src


def online_task_summary(
    config: OnlineConfig,
    title: str,
    scan_id: str,
    detectors: tuple[str, ...],
    frames_recorded: int,
    started_at: datetime,
    finished_at: datetime,
) -> dict[str, object]:
    """Online counterpart of the offline queue's /entry/task record (same top-level layout)."""
    return {
        "workflow": "online_1d",
        "task_name": title,
        "reduction_mode": "saxs",
        "detector_mode": "both" if len(detectors) > 1 else detectors[0].lower(),
        "detectors": list(detectors),
        "sequence": {
            # Online rows are per raw file; energy/group assignment is left to the offline task.
            "num_energies": None,
            "num_groups": int(frames_recorded),
            "num_frames": 1,
        },
        "sample_roles": {
            "gc_group": None,
            "air_group": None,
            "empty_group": None,
            "asaxs_pairs": [],
        },
        "thickness": {
            "capillary_thickness": None,
            "gc_thickness": None,
            "gc_q_range": None,
        },
        # No solvent is subtracted online; the offline task fits or sets the scale.
        "solvent_scale": {"solvent_scale_mode": None, "solvent_scale": None, "solvent_scale_q_range": None, "solvent_scale_exponent": None, "solvent_thickness": None, "solvent_scale_sets_thickness": None},
        # Online curves are never invariant-normalized; that is the offline task's last step.
        "invariant_normalization": {"invariant_normalization": None, "invariant_q_range": None},
        "energy": {
            # Online curves are integrated at the metadata energy; an offset is applied offline.
            "source": "Mono_Energy metadata of each raw frame",
            "energy_offset_ev": 0.0,
            "sample_energy_offsets_ev": {},
        },
        "calibration": _calibration_summary(config),
        "timing": {
            "last_run_seconds": max(0.0, (finished_at - started_at).total_seconds()),
            "last_run_finished_at": finished_at.isoformat(),
            "scope": "online plan: per-file 1-D integration from plan start (or first frame) to plan stop",
        },
        "acquisition": {
            "scan_id": scan_id,
            "online_detector_mode": config.detector_mode,
            **_acquisition_summary(config),
            "dataset_path": config.dataset_path,
            "file_ready_timeout_seconds": float(config.file_ready_timeout_seconds),
        },
    }


def _calibration_summary(config: OnlineConfig) -> dict[str, object]:
    """Same keys as the offline record; a detector this mode does not reduce stays empty."""
    summary: dict[str, object] = {}
    for key, prefix in (("Pil300K", "pil300k"), ("Eig1M", "eig1m")):
        try:
            setup = config.detector_setup(key)
        except KeyError:
            setup = None
        summary[f"{prefix}_poni"] = setup.poni if setup else ""
        summary[f"{prefix}_mask"] = setup.mask if setup else ""
        summary[f"{prefix}_monitor_key"] = setup.monitor_key if setup else ""
    # Online curves are normalized by the raw monitor; the monitor offset is an offline setting.
    summary["monitor_offset_mode"] = "off"
    summary["monitor_reference_key"] = ""
    summary["pil300k_monitor_offset"] = 0.0
    summary["eig1m_monitor_offset"] = 0.0
    summary["npt"] = int(config.npt)
    summary["unit"] = ONLINE_UNIT
    return summary


def _acquisition_summary(config: OnlineConfig) -> dict[str, str]:
    summary = {}
    for key, prefix in (("Pil300K", "saxs"), ("Eig1M", "waxs")):
        try:
            setup = config.detector_setup(key)
        except KeyError:
            continue
        summary[f"{prefix}_endpoint"] = setup.endpoint
        summary[f"{prefix}_detector_name"] = setup.bluesky_name
    return summary


@dataclass
class _Calibration:
    integrator: object
    mask: np.ndarray
    monitor_key: str
    fingerprint: CalibrationFingerprint
    energy_kev: float | None = None


@dataclass
class _Plan:
    detector: str
    scan_id: str
    started_at: datetime
    writer: FrameCurveWriter | None = None
    frames: int = 0
    seen: set[Path] = field(default_factory=set)
    title: str = ""
    write_errors: int = 0


class OnlineReductionEngine(QtCore.QObject):
    log = Signal(str)
    progress = Signal(str, int, int, int, int)
    curve_ready = Signal(object)
    image_ready = Signal(str, object, object)
    plan_exported = Signal(str, list)  # detector, [frames_1d file]
    detector_reset = Signal(str, str)  # detector key, scan id — a new plan started for that detector
    frame_failed = Signal(str, str, str)  # detector, raw path, reason
    error = Signal(str)
    ready = Signal()
    stopped = Signal()

    def __init__(self, config: OnlineConfig, v6_root: Path | None = None) -> None:
        super().__init__()
        self.config = config
        self.v6_root = v6_root
        self._plans: dict[str, _Plan] = {}
        self._calibrations: dict[str, _Calibration] = {}
        self._active = False
        self._core = None
        # Groups files reduced before any plan start document (no scan id) per run.
        self.run_id = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @Slot()
    def initialize(self) -> None:
        try:
            ensure_v6_importable(self.v6_root)
            from aswaxs_live.reduction import aswaxs_sequence

            self._core = aswaxs_sequence
            self._active = True
            self.log.emit("FrameByFrame online 1-D reduction engine is ready")
            self.ready.emit()
        except Exception as exc:
            self.error.emit(f"Could not initialize reduction engine: {exc}")

    def request_stop(self) -> None:
        """Thread-safe: skip files still queued for the engine thread."""
        self._active = False

    def _calibration(self, detector: str) -> _Calibration:
        calibration = self._calibrations.get(detector)
        if calibration is None:
            cfg = self.config
            setup = cfg.detector_setup(detector)
            poni, mask, monitor = setup.poni, setup.mask, setup.monitor_key
            poni_path = str(Path(poni).expanduser().resolve())
            mask_path = Path(mask).expanduser().resolve()
            calibration = _Calibration(
                integrator=self._core.load_poni(poni_path),
                mask=self._core._load_mask(mask_path),
                monitor_key=monitor,
                fingerprint=CalibrationFingerprint.from_files(
                    poni_path, mask_path, cfg.npt, ONLINE_UNIT, monitor, cfg.dataset_path
                ),
            )
            self._calibrations[detector] = calibration
        return calibration

    def _wait_until_readable(self, path: Path) -> None:
        """Read at once; wait and retry only while the detector is still writing the file."""
        deadline = time.monotonic() + max(0.0, float(self.config.file_ready_timeout_seconds))
        delays = iter(READY_RETRY_DELAYS)
        while True:
            reason = _readable_reason(path, self.config.dataset_path)
            if reason is None:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"source file is not ready ({reason}): {path}")
            time.sleep(min(next(delays, READY_RETRY_DELAYS[-1]), remaining))

    @Slot(str, str, object)
    def process_file(self, detector: str, path_text: str, _payload: object = None) -> None:
        if not self._active:
            return
        try:
            # abspath, not resolve(): resolve() turns a mapped drive (Y:) into \\server\share, so the
            # frames_1d file would be listed under a second name next to a folder scan of Y:.
            path = Path(os.path.abspath(Path(path_text).expanduser()))
            plan = self._plans.get(detector)
            if plan is None:
                plan = self._plans[detector] = _Plan(detector, "", datetime.now(timezone.utc))
            if path in plan.seen:
                return
            plan.title = plan.title or path.parent.parent.name
            calibration = self._calibration(detector)
            self._wait_until_readable(path)
            raw_energy_kev, image, monitor_value, _ = self._core.read_frame_inputs(
                path, self.config.dataset_path, calibration.monitor_key
            )
            if monitor_value is None:
                raise KeyError(f"monitor {calibration.monitor_key} not found in {path.name}")
            if monitor_value == 0:
                raise ValueError(f"monitor {calibration.monitor_key} is zero in {path.name}")
            # Hold the energy through readback jitter, as the offline stabilizer does;
            # changing the wavelength rebuilds pyFAI's lookup tables (~100 ms).
            if raw_energy_kev is not None and not energies_match(raw_energy_kev, calibration.energy_kev):
                calibration.integrator.wavelength = self._core.energy_kev_to_wavelength_m(raw_energy_kev)
                calibration.energy_kev = raw_energy_kev
            integration_energy = calibration.energy_kev if raw_energy_kev is not None else None
            q, intensity, sigma = self._core.integrate_image_with_counting_error(
                calibration.integrator, image, calibration.mask, self.config.npt, ONLINE_UNIT
            )
            plan.seen.add(path)
            plan.frames += 1
            saved = self._record(plan, calibration, path, raw_energy_kev, integration_energy, monitor_value, q, intensity, sigma, image.shape)
            self._emit_image_preview(detector, image, path, plan, calibration.mask)
            self.curve_ready.emit(
                {
                    "detector": detector,
                    "sequence_index": plan.frames,
                    "energy_index": 1,
                    "group_index": plan.frames,
                    "frame_index": 1,
                    "energy_kev": np.nan if raw_energy_kev is None else float(raw_energy_kev),
                    "monitor_value": float(monitor_value),
                    "source_path": str(path),
                    "experiment_title": plan.title,
                    "scan_id": plan.scan_id,
                    "run_id": self.run_id,
                    # Where the curve is saved, so the browser can drop it from RAM
                    # once the plan is over and read it back when it is plotted.
                    "frames_1d_path": str(plan.writer.path) if saved else "",
                    "frames_1d_row": plan.writer.rows - 1 if saved else -1,
                    "q": np.asarray(q, dtype=np.float32),
                    "intensity": np.asarray(intensity / monitor_value, dtype=np.float32),
                    "sigma": np.asarray(sigma / abs(monitor_value), dtype=np.float32),
                }
            )
            self.progress.emit(detector, plan.frames, 1, plan.frames, 1)
        except Exception as exc:
            self.error.emit(f"{detector}: reduction failed: {exc}")
            self.frame_failed.emit(detector, str(path_text), str(exc))

    def _record(
        self,
        plan: _Plan,
        calibration: _Calibration,
        path: Path,
        raw_energy_kev: float | None,
        energy_kev: float | None,
        monitor_value: float,
        q: np.ndarray,
        intensity: np.ndarray,
        sigma: np.ndarray,
        image_shape: tuple[int, ...],
    ) -> bool:
        """Append the row to the plan's frames_1d file; False when it was not saved.

        A failed append costs that row only: the writer opens the file for each append, so a
        moment when it is busy (another program reading it) does not end saving for the plan.
        """
        try:
            if plan.writer is None:
                setup = self.config.detector_setup(plan.detector)
                plan.writer = FrameCurveWriter(
                    _unique_plan_path(path, plan.scan_id),
                    calibration.fingerprint,
                    {
                        "detector": plan.detector,
                        "scan_id": plan.scan_id,
                        "experiment": plan.title,
                        "poni_file": setup.poni,
                        "mask_file": setup.mask,
                        "started_at": plan.started_at.isoformat(),
                    },
                )
                self.log.emit(f"{plan.detector}: recording 1-D curves to {plan.writer.path}")
            plan.writer.append(
                source_path=path,
                source_size=os.stat(path).st_size,
                raw_energy_kev=raw_energy_kev,
                energy_kev=energy_kev,
                monitor_value=monitor_value,
                q=q,
                intensity=intensity,
                sigma=sigma,
                image_shape=image_shape,
            )
        except Exception as exc:
            plan.write_errors += 1
            if plan.write_errors in (1, 10, 100) or plan.write_errors % 1000 == 0:
                self.error.emit(
                    f"{plan.detector}: 1-D curve of {path.name} not saved ({plan.write_errors} so far this plan); "
                    f"display continues and the next frame is tried again: {exc}"
                )
            return False
        return True

    def _emit_image_preview(
        self, detector: str, image: np.ndarray, path: Path, plan: _Plan, mask: np.ndarray | None = None
    ) -> None:
        values = np.asarray(image)
        row_step = max(1, int(np.ceil(values.shape[0] / 700)))
        column_step = max(1, int(np.ceil(values.shape[1] / 700)))
        sampled = values[::row_step, ::column_step]
        preview = np.asarray(sampled, dtype=np.float32)
        # Gap / dead pixels carry the type's largest value (Eiger uint32: 4294967295); as NaN they are
        # left out of the auto colour range and drawn blank instead of as the brightest pixels.
        # read_frame_inputs hands the image over as float32, where that value reads 4294967296.
        if np.issubdtype(sampled.dtype, np.unsignedinteger):
            preview[sampled == np.iinfo(sampled.dtype).max] = np.nan
        else:
            preview[preview >= GAP_PIXEL_FLOAT] = np.nan
        metadata: dict[str, object] = {
            "sequence_index": plan.frames,
            "energy_index": 1,
            "group_index": plan.frames,
            "frame_index": 1,
            "source_path": str(path),
            "experiment_title": plan.title,
        }
        # The integration mask (True = masked), sampled like the image, for the plotter's Mask option.
        if mask is not None and np.shape(mask) == values.shape[:2]:
            metadata["mask"] = np.asarray(mask, dtype=bool)[::row_step, ::column_step].copy()
        self.image_ready.emit(detector, preview, metadata)

    def _close_plan(self, detector: str) -> Path | None:
        """Write the plan's task record once and drop it from memory."""
        plan = self._plans.pop(detector, None)
        if plan is None or plan.writer is None or not plan.writer.rows:
            return None
        try:
            write_task_record(
                plan.writer.path,
                online_task_summary(
                    self.config,
                    plan.title,
                    plan.scan_id,
                    (detector,),
                    plan.writer.rows,
                    plan.started_at,
                    datetime.now(timezone.utc),
                ),
            )
        except Exception as exc:
            self.error.emit(f"{detector}: could not write task record: {exc}")
        return plan.writer.path

    @Slot(str, str)
    def reset_detector(self, detector: str, scan_id: str = "") -> None:
        """New Bluesky plan (``start`` document): close the previous plan's file and start fresh."""
        if not self._active:
            return  # stopped: a start document still queued must not open a new plan
        self._close_plan(detector)
        self._plans[detector] = _Plan(detector, str(scan_id or ""), datetime.now(timezone.utc))
        self.log.emit(f"{detector}: new plan S{scan_id}")
        self.detector_reset.emit(detector, str(scan_id or ""))

    @Slot(str, str)
    def finalize_plan(self, detector: str, scan_id: str = "") -> None:
        """Bluesky ``stop`` document: finish the plan's 1-D file."""
        if not self._active:
            return  # shutdown() has already closed every plan
        path = self._close_plan(detector)
        if path is not None:
            self.log.emit(f"{detector}: plan complete — 1-D curves in {path}")
            self.plan_exported.emit(detector, [str(path)])

    @Slot()
    def shutdown(self) -> None:
        self._active = False
        for detector in list(self._plans):
            self._close_plan(detector)
        self._calibrations.clear()
        self.stopped.emit()


def _readable_reason(path: Path, dataset_path: str) -> str | None:
    """None when the raw file opens read-only with a non-empty image dataset."""
    if not path.is_file():
        return "missing"
    try:
        with h5py.File(path, "r") as handle:
            dataset = handle.get(dataset_path)
            if dataset is None:
                return f"missing dataset {dataset_path}"
            if dataset.size == 0:
                return f"empty dataset {dataset_path}"
    except OSError as exc:
        return f"hdf5 not readable yet: {exc}"
    return None


def _unique_plan_path(first_raw: Path, scan_id: str) -> Path:
    directory = frame_curve_dir_for_raw(first_raw)
    experiment = first_raw.parent.parent.name
    plan = f"S{scan_id}" if scan_id else datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{experiment}_{plan}_{first_raw.parent.name}"
    candidate = directory / f"{stem}{FRAME_CURVES_SUFFIX}"
    number = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{number:03d}{FRAME_CURVES_SUFFIX}"
        number += 1
    return candidate
