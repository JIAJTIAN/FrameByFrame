"""Checks of the online reducer's setup inputs, run before a reduction starts.

The plain checks (file types, endpoint format) need nothing but the text; the
calibration and raw-file checks load the PONI, the mask and one raw frame so a
swapped mask or a wrong monitor name is reported at Save, not at the first frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np

from aswaxs_live.workflows.task import BEAM_STOP_MONITORS, default_monitor_key

from .config import DETECTOR_LABELS, DetectorSetup

PONI_SUFFIXES = (".poni",)
MASK_SUFFIXES = (".msk", ".edf", ".npy")
PONI_FILTER = "PONI files (*.poni)"
MASK_FILTER = "Mask files (*.msk *.edf *.npy)"
RAW_FILTER = "Raw HDF5 files (*.h5 *.hdf5)"
# Monitor names offered in the drop-down before a raw file has been read.
# Beam-stop diode that normalizes the frames: the SAXS beam stop (SPDS) when SAXS is in,
# for both detectors in SAXS + WAXS mode; the WAXS beam stop (WPDS) only for WAXS alone.
DEFAULT_MONITOR = {"Pil300K": default_monitor_key("pil300k"), "Eig1M": default_monitor_key("eig1m")}
PAIR_MONITOR = default_monitor_key("both")


def monitor_choices(default: str) -> tuple[str, ...]:
    """Every beam-stop monitor name, *default* first; not limited to one detector's diode."""
    return (default, *(name for name in BEAM_STOP_MONITORS if name != default))


MONITOR_CHOICES = {key: monitor_choices(value) for key, value in DEFAULT_MONITOR.items()}
# Words expected in the PONI's detector name for each detector slot.
DETECTOR_FAMILIES = {"Pil300K": ("pilatus",), "Eig1M": ("eiger",)}
MONITOR_NAME_HINTS = ("pd", "monitor", "i0", "ion", "diode", "current", "counter")
_ENDPOINT = re.compile(r"^tcp://(?P<host>[^\s:/]+):(?P<port>\d{1,5})$")


def clean_path(text: str) -> str:
    """A path as typed or pasted: no surrounding blanks or quotes ("Copy as path" adds quotes)."""
    value = str(text).strip()
    while len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def endpoint_problem(endpoint: str) -> str | None:
    """Why a ZMQ endpoint cannot be used, or None."""
    value = str(endpoint).strip()
    if not value:
        return "is empty"
    if value.startswith(("ipc://", "inproc://")):
        return None
    match = _ENDPOINT.match(value)
    if match is None:
        return f"must look like tcp://<host>:<port>, not {value}"
    if not 1 <= int(match.group("port")) <= 65535:
        return f"port {match.group('port')} is outside 1-65535"
    return None


def file_problem(value: str, suffixes: tuple[str, ...], what: str) -> str | None:
    """Why a PONI or mask path cannot be used, or None."""
    path = clean_path(value)
    if not path:
        return f"{what} file is not set"
    if Path(path).suffix.lower() not in suffixes:
        return f"{what} file must be {' or '.join(suffixes)}: {Path(path).name}"
    if not Path(path).expanduser().is_file():
        return f"{what} file does not exist: {path}"
    return None


@dataclass
class CheckResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    monitor_candidates: list[str] = field(default_factory=list)
    mask_shape: tuple[int, int] | None = None


def _detector_shape(detector) -> tuple[int, int] | None:
    shape = getattr(detector, "shape", None) or getattr(detector, "max_shape", None)
    return tuple(int(value) for value in shape) if shape else None


def check_calibration(setup: DetectorSetup) -> CheckResult:
    """Load one detector's PONI and mask and compare them."""
    from aswaxs_live.reduction import aswaxs_sequence as core

    label = f"{DETECTOR_LABELS.get(setup.key, setup.key)} ({setup.key})"
    result = CheckResult()
    poni_path = Path(clean_path(setup.poni)).expanduser()
    try:
        keys = {line.split(":", 1)[0].strip().lower() for line in poni_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ":" in line and not line.lstrip().startswith("#")}
    except OSError as exc:
        result.errors.append(f"{label}: the PONI file cannot be read ({exc}).")
        return result
    # pyFAI accepts any text and falls back to a 1 m generic detector; a real PONI names its distance.
    if "distance" not in keys:
        result.errors.append(f"{label}: {poni_path.name} is not a pyFAI PONI file (no Distance entry).")
        return result
    try:
        integrator = core.load_poni(str(Path(clean_path(setup.poni)).expanduser()))
    except Exception as exc:
        result.errors.append(f"{label}: the PONI file cannot be read by pyFAI ({exc}).")
        return result
    try:
        mask = np.asarray(core._load_mask(Path(clean_path(setup.mask)).expanduser()), dtype=bool)
    except Exception as exc:
        result.errors.append(f"{label}: the mask file cannot be read ({exc}).")
        return result
    result.mask_shape = tuple(int(value) for value in mask.shape)
    detector = integrator.detector
    name = str(getattr(detector, "name", "") or "")
    shape = _detector_shape(detector)
    result.notes.append(
        f"{label}: PONI detector {name or 'not named'}"
        + (f" {shape[0]}\u00d7{shape[1]}" if shape else "")
        + f", distance {integrator.dist * 1000:.1f} mm; mask {mask.shape[0]}\u00d7{mask.shape[1]}, "
        f"{100.0 * float(mask.mean()):.1f}% of pixels masked."
    )
    if shape and mask.shape != shape:
        result.errors.append(
            f"{label}: the mask is {mask.shape[0]}\u00d7{mask.shape[1]} but the PONI detector {name} is "
            f"{shape[0]}\u00d7{shape[1]}. Is it the other detector's mask?"
        )
    if mask.size and mask.all():
        result.errors.append(f"{label}: the mask hides every pixel (inverted mask?).")
    families = DETECTOR_FAMILIES.get(setup.key, ())
    # A PONI saved from pixel sizes only names the generic "Detector"; nothing to compare then.
    if name and name.lower() != "detector" and families and not any(word in name.lower() for word in families):
        result.warnings.append(
            f"{label}: the PONI is for detector {name}. Is it the other detector's PONI?"
        )
    return result


def _ndattr_scalars(handle) -> list[str]:
    from aswaxs_live.reduction.aswaxs_sequence import NDATTR_PREFIX

    group = handle.get(NDATTR_PREFIX)
    names = []
    if group is None:
        return names
    for name, item in group.items():
        shape = getattr(item, "shape", None)
        dtype = getattr(item, "dtype", None)
        if shape is None or dtype is None or dtype.kind not in "iuf" or int(np.prod(shape)) > 16:
            continue
        names.append(str(name))
    return sorted(names, key=lambda key: (not _monitor_like(key), key.lower()))


def _monitor_like(name: str) -> bool:
    """A count-like name; amplifier gain settings (SPD_Sens, ..._Unit) are not monitors."""
    lowered = name.lower()
    if lowered.endswith(("_sens", "_unit", "_gain")):
        return False
    return any(hint in lowered for hint in MONITOR_NAME_HINTS)


def check_raw_file(setup: DetectorSetup, raw_path: str, dataset_path: str) -> CheckResult:
    """Read one raw frame (read-only) and check it against the setup of its detector."""
    import h5py
    from aswaxs_live.reduction.aswaxs_sequence import read_ndattr_scalar_from_handle

    label = f"{DETECTOR_LABELS.get(setup.key, setup.key)} ({setup.key})"
    result = check_calibration(setup) if not (
        file_problem(setup.poni, PONI_SUFFIXES, "PONI") or file_problem(setup.mask, MASK_SUFFIXES, "mask")
    ) else CheckResult(errors=[f"{label}: choose a valid PONI and mask first."])
    path = Path(clean_path(raw_path))
    try:
        handle = h5py.File(path, "r")
    except OSError as exc:
        result.errors.append(f"{path.name} cannot be opened ({exc}).")
        return result
    with handle:
        result.monitor_candidates = _ndattr_scalars(handle)
        dataset = handle.get(str(dataset_path).strip())
        if dataset is None or not hasattr(dataset, "shape"):
            result.errors.append(f"{path.name} has no dataset {dataset_path}.")
        else:
            frame_shape = tuple(int(value) for value in dataset.shape[-2:])
            shape_text = "\u00d7".join(str(value) for value in dataset.shape)
            result.notes.append(f"{path.name}: {dataset_path} {shape_text}.")
            mask_shape = result.mask_shape
            if mask_shape is not None and mask_shape != frame_shape:
                result.errors.append(
                    f"{label}: the frame is {frame_shape[0]}\u00d7{frame_shape[1]} "
                    f"but the mask is {mask_shape[0]}\u00d7{mask_shape[1]}."
                )
        value = read_ndattr_scalar_from_handle(handle, setup.monitor_key) if setup.monitor_key else None
        if not setup.monitor_key:
            result.errors.append(f"{label}: the monitor is not set.")
        elif value is None:
            found = ", ".join(result.monitor_candidates[:8]) or "none"
            result.errors.append(f"{label}: monitor {setup.monitor_key} is not in {path.name}. Found: {found}.")
        elif value == 0:
            result.errors.append(f"{label}: monitor {setup.monitor_key} is zero in {path.name}.")
        else:
            result.notes.append(f"Monitor {setup.monitor_key} = {value:g}.")
    from aswaxs_live.reduction.geometry_checks import calibration_position_problem  # pylint: disable=import-outside-toplevel

    position_problem = calibration_position_problem(setup.key, setup.poni, path)
    if position_problem:
        result.warnings.append(position_problem)
    return result
