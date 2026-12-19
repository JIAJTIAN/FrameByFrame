"""Stage markers for analysis.h5: record which stages finished and with which inputs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import h5py

from .. import __version__
from .analysis_h5 import ANALYSIS_FORMAT_VERSION, file_sha256, latest_versioned_name

STAGE_METHOD_VERSIONS = {"reduction": 1, "stitching": 1, "corrections": 1}

REDUCTION_GROUP = "entry/process_01_reduction"
STITCHING_GROUP = "entry/stitched_averages"
BACKGROUND_GROUP = "entry/process_02_background_subtraction"
GC_GROUP = "entry/process_03_glassy_carbon_normalization"
ASAXS_OUTPUTS_GROUP = "entry/asaxs_outputs"
HISTORY_DATASET = "entry/history"

_FORMAT_ATTR = "analysis_format_version"
_STATUS_ATTR = "stage_status"
_STAGE_GROUP_PREFIXES = ("process_", "stitched_averages", "asaxs_outputs")


class FileState(Enum):
    MISSING = "missing"
    UNREADABLE = "unreadable"
    OLDER = "older"
    CURRENT = "current"
    NEWER = "newer"


class AnalysisFileError(RuntimeError):
    """An existing HDF5 analysis file could not be opened or read; nothing may be deleted."""


class StageState(Enum):
    NOT_DONE = "not_done"
    DONE = "done"
    DONE_UNKNOWN_INPUTS = "done_unknown_inputs"


def software_version() -> str:
    """The version of the code that is running (not the installed package metadata,
    which is stale in an editable install)."""
    return __version__


def _canonical_json(record: Mapping) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def record_sha256(record: Mapping) -> str:
    return hashlib.sha256(_canonical_json(record).encode("utf-8")).hexdigest()


def raw_file_identity(paths: Sequence[Path]) -> list[list]:
    identity = []
    for path in paths:
        path = Path(path)
        identity.append([path.parent.parent.name, path.name, path.stat().st_size])
    return identity


def reduction_input_record(
    *,
    raw_files: Sequence[Path],
    dataset_path: str,
    poni: str | Path,
    mask: str | Path,
    npt: int,
    unit: str,
    monitor_key: str,
    num_energies: int,
    num_groups: int,
    num_frames: int,
    outlier_zmax: float,
    delta_energy_percent: float,
    energy_offset_ev: float = 0.0,
    energy_trend_tolerance: float | None = None,
    population_choices: Sequence[str] | None = None,
    monitor_offset: Mapping | None = None,
) -> dict:
    record = {
        "stage": "reduction",
        "method_version": STAGE_METHOD_VERSIONS["reduction"],
        "raw_files": raw_file_identity(raw_files),
        "dataset_path": dataset_path,
        "poni_sha256": file_sha256(poni),
        "mask_sha256": file_sha256(mask),
        "npt": npt,
        "unit": unit,
        "monitor_key": monitor_key,
        "num_energies": num_energies,
        "num_groups": num_groups,
        "num_frames": num_frames,
        "outlier_zmax": outlier_zmax,
        "delta_energy_percent": delta_energy_percent,
    }
    # Only recorded when used, so files made without an offset still match a task without one.
    if energy_offset_ev:
        record["energy_offset_ev"] = float(energy_offset_ev)
    # Same rule for the energy-trend check: only a non-default tolerance is recorded, so files
    # reduced before the check existed still match (Redo Analysis applies the check to them).
    from aswaxs_live.reduction.energy_trend import DEFAULT_TOLERANCE  # pylint: disable=import-outside-toplevel

    if energy_trend_tolerance is not None and float(energy_trend_tolerance) != DEFAULT_TOLERANCE:
        record["energy_trend_tolerance"] = float(energy_trend_tolerance)
    if population_choices:
        record["population_choices"] = sorted(str(value) for value in population_choices)
    # Monitor offset (6.21.0): only when not off, so files reduced before it still match.
    if monitor_offset:
        record["monitor_offset"] = dict(monitor_offset)
    return record


def stitching_input_record(
    *,
    pil300k_reduction: Mapping | None,
    eig1m_reduction: Mapping | None,
    overlap_q_max: float,
) -> dict:
    return {
        "stage": "stitching",
        "method_version": STAGE_METHOD_VERSIONS["stitching"],
        "Pil300K_reduction_sha256": None if pil300k_reduction is None else record_sha256(pil300k_reduction),
        "Eig1M_reduction_sha256": None if eig1m_reduction is None else record_sha256(eig1m_reduction),
        "overlap_q_max": overlap_q_max,
    }


def corrections_input_record(
    *,
    upstream_stage: str,
    upstream_record: Mapping | None,
    air_group: int | None,
    empty_group: int | None,
    gc_group: int | None,
    capillary_thickness: float,
    gc_thickness: float,
    gc_q_range: Sequence[float],
    gc_reference: str,
    asaxs_pairs: Sequence[str],
    subtract_fluorescence: bool,
    solvent_scale: Mapping | None = None,
    invariant: Mapping | None = None,
) -> dict:
    record = {
        "stage": "corrections",
        "method_version": STAGE_METHOD_VERSIONS["corrections"],
        "upstream_stage": upstream_stage,
        "upstream_sha256": None if upstream_record is None else record_sha256(upstream_record),
        "air_group": air_group,
        "empty_group": empty_group,
        "gc_group": gc_group,
        "capillary_thickness": capillary_thickness,
        "gc_thickness": gc_thickness,
        "gc_q_range": list(gc_q_range),
        "gc_reference": gc_reference,
        "asaxs_pairs": list(asaxs_pairs),
        "subtract_fluorescence": subtract_fluorescence,
    }
    if solvent_scale is not None:  # absent = the pre-6.13 fixed 1.0, so older records still match
        record["solvent_scale"] = dict(solvent_scale)
    if invariant is not None:  # absent = off, so records written before 6.24.0 still match
        record["invariant_normalization"] = dict(invariant)
    return record


def _text(value) -> str | None:
    if value is None:
        return None
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def _has_hdf5_signature(path: Path) -> bool:
    """True when the HDF5 superblock signature is at offset 0, 512, 1024, 2048, ... (as H5Fis_hdf5 searches).

    Reading the bytes directly (not ``h5py.is_hdf5``, which opens the file through
    the HDF5 library) keeps a locked or busy HDF5 file from looking like junk.
    An ``OSError`` while reading propagates to the caller.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        offset = 0
        while offset + len(_HDF5_SIGNATURE) <= size:
            handle.seek(offset)
            if handle.read(len(_HDF5_SIGNATURE)) == _HDF5_SIGNATURE:
                return True
            offset = 512 if offset == 0 else offset * 2
    return False


def _format_version(value) -> int | None:
    """The integer format version, or None when the attribute is not a whole number."""
    if isinstance(value, (bytes, str)):
        try:
            return int(_text(value).strip())
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else None


def _cannot_open(path: Path, exc: Exception, verb: str = "open") -> AnalysisFileError:
    return AnalysisFileError(
        f"could not {verb} {path} ({exc}); nothing was deleted — close other programs using it or run Redo Analysis"
    )


def analysis_file_state(path: Path) -> FileState:
    """State of an analysis file.

    UNREADABLE means "not an HDF5 file at all" (empty, or no HDF5 signature):
    only such a file may be deleted and rebuilt. An existing HDF5 file that
    cannot be opened raises ``AnalysisFileError`` instead, so a busy or locked
    finished result is never mistaken for junk. A format version that is not a
    whole number counts as NEWER (unrecognised files are left untouched).
    """
    path = Path(path)
    if not path.exists():
        return FileState.MISSING
    try:
        if path.stat().st_size == 0 or not _has_hdf5_signature(path):
            return FileState.UNREADABLE
    except OSError as exc:
        raise _cannot_open(path, exc) from exc
    try:
        with h5py.File(path, "r") as handle:
            raw_version = handle.attrs.get(_FORMAT_ATTR)
    except Exception as exc:
        raise _cannot_open(path, exc) from exc
    if raw_version is None:
        return FileState.OLDER
    version = _format_version(raw_version)
    if version is None or version > ANALYSIS_FORMAT_VERSION:
        return FileState.NEWER
    return FileState.CURRENT if version == ANALYSIS_FORMAT_VERSION else FileState.OLDER


def _resolve_group(handle: h5py.File, group_path: str):
    parent_path, _, base = group_path.rpartition("/")
    if parent_path and parent_path not in handle:
        return None
    parent = handle[parent_path] if parent_path else handle
    name = latest_versioned_name(parent, base)
    return None if name is None else parent[name]


def stage_state(path: Path, group_path: str) -> StageState:
    file_state = analysis_file_state(path)
    if file_state in (FileState.MISSING, FileState.UNREADABLE):
        return StageState.NOT_DONE
    try:
        handle = h5py.File(path, "r")
    except Exception as exc:
        raise _cannot_open(path, exc) from exc
    try:
        with handle:
            group = _resolve_group(handle, group_path)
            if group is None:
                return StageState.NOT_DONE
            if _text(group.attrs.get(_STATUS_ATTR)) == "done":
                return StageState.DONE
    except Exception as exc:
        raise _cannot_open(path, exc, "read") from exc
    if file_state == FileState.OLDER:
        return StageState.DONE_UNKNOWN_INPUTS
    return StageState.NOT_DONE


def read_input_record(path: Path, group_path: str) -> dict | None:
    try:
        with h5py.File(path, "r") as handle:
            group = _resolve_group(handle, group_path)
            if group is None:
                return None
            raw = _text(group.attrs.get("input_record"))
    except Exception:
        return None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def read_stage_parameter(path: Path, group_path: str, name: str) -> str | None:
    """The text of ``<stage group>/parameters/<name>``, or None when absent or unreadable."""
    try:
        with h5py.File(path, "r") as handle:
            group = _resolve_group(handle, group_path)
            if group is None or "parameters" not in group or name not in group["parameters"]:
                return None
            value = group["parameters"][name][()]
    except Exception:
        return None
    return _text(value)


def mark_stage_done(path: Path, group_path: str, stage: str, input_record: Mapping, *, history: bool = True) -> None:
    """Mark ``group_path`` done with its input record (status written last).

    ``history=False`` skips the ``entry/history`` line, for the extra groups of a
    stage made of several groups (one history line per stage written).
    """
    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    version = software_version()
    with h5py.File(path, "a") as handle:
        group = _resolve_group(handle, group_path)
        if group is None:
            raise KeyError(f"{group_path} not found in {path}")
        group.attrs["stage_name"] = stage
        group.attrs["stage_method_version"] = STAGE_METHOD_VERSIONS.get(stage, 0)
        group.attrs["software_version"] = version
        group.attrs["input_record"] = _canonical_json(input_record)
        group.attrs["finished_at"] = finished_at
        group.attrs[_STATUS_ATTR] = "done"  # written last

        if history:
            _append_history(handle, f"{finished_at} | {stage} | done | {version}")

        if _FORMAT_ATTR not in handle.attrs:
            entry = handle["entry"]
            unmarked = [
                name
                for name in entry
                if name.startswith(_STAGE_GROUP_PREFIXES)
                and isinstance(entry[name], h5py.Group)
                and entry[name] != group
                and _text(entry[name].attrs.get(_STATUS_ATTR)) != "done"
            ]
            if not unmarked:
                handle.attrs[_FORMAT_ATTR] = ANALYSIS_FORMAT_VERSION


def _append_history(handle: h5py.File, line: str) -> None:
    if HISTORY_DATASET in handle:
        dataset = handle[HISTORY_DATASET]
        dataset.resize((dataset.shape[0] + 1,))
    else:
        dataset = handle.create_dataset(HISTORY_DATASET, shape=(1,), maxshape=(None,), dtype=h5py.string_dtype("utf-8"))
    dataset[-1] = line


def record_differences(stage: str, stored: Mapping, current: Mapping) -> list[str]:
    messages = []
    for key in sorted((set(stored) | set(current)) - {"stage"}):
        old, new = stored.get(key), current.get(key)
        if old == new:
            continue
        if key == "raw_files":
            old, new = old or [], new or []
            differ = sum(a != b for a, b in zip(old, new)) + abs(len(old) - len(new))
            messages.append(
                f"{stage}: file used {len(old)} raw files, task has {len(new)} ({differ} differ); redo analysis to apply"
            )
        elif key == "monitor_offset":
            messages.append(
                f"{stage}: file used monitor offset {_monitor_offset_text(old)}, task says {_monitor_offset_text(new)}; "
                "redo analysis to apply"
            )
        else:
            messages.append(f"{stage}: file used {key} {old}, task says {new}; redo analysis to apply")
    return messages


def _monitor_offset_text(record: Mapping | None) -> str:
    if not record:
        return "off"
    text = str(record.get("mode", "?"))
    if record.get("mode") == "manual":
        text += f" {float(record.get('manual_value', 0.0)):g} counts"
    return f"{text} (reference {record.get('reference_key', '?')})"
