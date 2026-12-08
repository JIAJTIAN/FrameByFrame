"""Stage markers for analysis.h5: record which stages finished and with which inputs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from importlib import metadata
from pathlib import Path

import h5py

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


class StageState(Enum):
    NOT_DONE = "not_done"
    DONE = "done"
    DONE_UNKNOWN_INPUTS = "done_unknown_inputs"


def software_version() -> str:
    try:
        return metadata.version("framebyframe-aswaxs")
    except Exception:
        return "unknown"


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
) -> dict:
    return {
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
) -> dict:
    return {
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


def _text(value) -> str | None:
    if value is None:
        return None
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def analysis_file_state(path: Path) -> FileState:
    path = Path(path)
    if not path.exists():
        return FileState.MISSING
    try:
        with h5py.File(path, "r") as handle:
            version = handle.attrs.get(_FORMAT_ATTR)
    except Exception:
        return FileState.UNREADABLE
    if version is None:
        return FileState.OLDER
    try:
        version = int(version)
    except (TypeError, ValueError):
        return FileState.UNREADABLE
    if version == ANALYSIS_FORMAT_VERSION:
        return FileState.CURRENT
    return FileState.NEWER if version > ANALYSIS_FORMAT_VERSION else FileState.OLDER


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
        with h5py.File(path, "r") as handle:
            group = _resolve_group(handle, group_path)
            if group is None:
                return StageState.NOT_DONE
            if _text(group.attrs.get(_STATUS_ATTR)) == "done":
                return StageState.DONE
    except Exception:
        return StageState.NOT_DONE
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


def mark_stage_done(path: Path, group_path: str, stage: str, input_record: Mapping) -> None:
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

        line = f"{finished_at} | {stage} | done | {version}"
        if HISTORY_DATASET in handle:
            history = handle[HISTORY_DATASET]
            history.resize((history.shape[0] + 1,))
        else:
            history = handle.create_dataset(
                HISTORY_DATASET, shape=(1,), maxshape=(None,), dtype=h5py.string_dtype("utf-8")
            )
        history[-1] = line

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
        else:
            messages.append(f"{stage}: file used {key} {old}, task says {new}; redo analysis to apply")
    return messages
