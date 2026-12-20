"""Task queue model for FrameByFrame-ASWAXS GUI runs."""

from __future__ import annotations

import json
import os
import re
import threading
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping, Sequence

from aswaxs_live.workflows.task import ANALYSIS_SUFFIX, AsaxsPair, TaskSpec, safe_name, task_output_dir
from aswaxs_live.paths import PROJECT_DIR
from aswaxs_live.reduction.monitor_offset import record_settings as monitor_offset_record
from aswaxs_live.reduction.stage_markers import (
    ASAXS_OUTPUTS_GROUP,
    BACKGROUND_GROUP,
    GC_GROUP,
    REDUCTION_GROUP,
    STITCHING_GROUP,
    FileState,
    StageState,
    analysis_file_state,
    corrections_input_record,
    mark_stage_done,
    read_input_record,
    read_stage_parameter,
    record_differences,
    reduction_input_record,
    stage_state,
    stitching_input_record,
)
from aswaxs_live.reduction.geometry_checks import calibration_position_problem, stitch_ratio_problems
from aswaxs_live.reduction.sequence import collect_files
from aswaxs_live.reduction.invariant import read_invariant_warnings
from aswaxs_live.reduction.stitching import (
    DEFAULT_OVERLAP_Q_MAX,
    StitchedAsaxsSettings,
    read_detector_group_averages,
    stitch_factor_table,
    update_live_stitched_averages,
    write_stitched_asaxs_outputs,
)
from aswaxs_live.reduction.analysis_h5 import create_empty_analysis_h5, write_task_record
from aswaxs_live.reduction.xanos_export import (
    ASWAXS_FOLDER_NAME,
    FORMAT_FOLDER_NAMES,
    export_analysis_h5_to_xanos_format,
    format_output_folder,
)


DEFAULT_QUEUE_PATH = PROJECT_DIR / "aswaxs_v6_queue.json"
GC_REFERENCE = "NIST_SRM3600_builtin"
OLDER_FILE_NOTE = "older analysis file: stages kept, inputs not recorded"
_KEPT_STATES = (StageState.DONE, StageState.DONE_UNKNOWN_INPUTS)
_DETECTORS = ("Pil300K", "Eig1M")
_ALL_CORRECTIONS_GROUPS = (BACKGROUND_GROUP, GC_GROUP, ASAXS_OUTPUTS_GROUP)
REDUCED_FRAME_RE = re.compile(r"(?:\[(?P<label>[^\]]+)\]\s*)?Reduced frame\s+(?P<done>\d+)/(?P<total>\d+)")


class _SmoothedFrameRate:
    """Estimate recent aggregate throughput without displaying bursty ETAs."""

    def __init__(self, started_at: float, *, window_seconds: float = 30.0, alpha: float = 0.25) -> None:
        self.started_at = float(started_at)
        self.window_seconds = max(5.0, float(window_seconds))
        self.alpha = max(0.05, min(1.0, float(alpha)))
        self.samples: deque[tuple[float, int]] = deque([(self.started_at, 0)])
        self.last_completed = 0
        self.smoothed_rate = 0.0

    def update(self, completed: int, now: float | None = None) -> float:
        now = time.monotonic() if now is None else float(now)
        completed = max(0, int(completed))
        if completed < self.last_completed:
            self.samples = deque([(now, completed)])
            self.last_completed = completed
            self.smoothed_rate = 0.0
            return 0.0
        if completed > self.last_completed:
            self.samples.append((now, completed))
            self.last_completed = completed
            cutoff = now - self.window_seconds
            while len(self.samples) > 2 and self.samples[1][0] <= cutoff:
                self.samples.popleft()
            first_time, first_count = self.samples[0]
            span = now - first_time
            if span >= 1.0 and completed > first_count:
                recent_rate = (completed - first_count) / span
            else:
                elapsed = now - self.started_at
                recent_rate = completed / elapsed if elapsed > 0 else 0.0
            if recent_rate > 0:
                self.smoothed_rate = (
                    recent_rate
                    if self.smoothed_rate <= 0
                    else self.alpha * recent_rate + (1.0 - self.alpha) * self.smoothed_rate
                )
        return self.smoothed_rate


def scan_detector_files(folder: Path, pattern: str = "*.h5") -> tuple[int, int]:
    pil = folder / "Pil300K"
    eig = folder / "Eig1M"
    pil_count = sum(1 for path in pil.glob(pattern) if path.is_file()) if pil.exists() else 0
    eig_count = sum(1 for path in eig.glob(pattern) if path.is_file()) if eig.exists() else 0
    return pil_count, eig_count


def sort_h5_files(paths: list[str | Path]) -> list[Path]:
    resolved = [Path(path).expanduser() for path in paths if str(path).strip()]
    return sorted(resolved, key=_data_file_sort_key)


def _data_file_sort_key(path: Path) -> tuple[tuple[int, ...], list[object], str]:
    parts = re.split(r"(\d+)", path.name)
    numbers = tuple(int(part) for part in parts if part.isdigit())
    natural = [int(part) if part.isdigit() else part.lower() for part in parts]
    return numbers, natural, path.name.lower()


def task_to_json(task: TaskSpec) -> dict[str, object]:
    return asdict(task)


def task_from_json(payload: dict[str, object]) -> TaskSpec:
    pairs = [AsaxsPair(**item) for item in payload.get("asaxs_pairs", [])]  # type: ignore[arg-type]
    clean = dict(payload)
    clean["asaxs_pairs"] = pairs
    clean.setdefault("pil300k_files", [])
    clean.setdefault("eig1m_files", [])
    clean.setdefault("detector_mode", "both")
    clean.setdefault("reduction_mode", "asaxs")
    clean.setdefault("pil300k_monitor_key", "SPDS")
    clean.setdefault("eig1m_monitor_key", "WPDS")
    # Tasks saved before 6.21.0 keep the uncorrected monitor until edited.
    clean.setdefault("monitor_offset_mode", "off")
    clean.setdefault("last_run_seconds", None)
    clean.setdefault("last_run_finished_at", "")
    # Tasks saved before 6.13.0 subtracted the solvent unscaled; they keep doing so until edited.
    clean.setdefault("solvent_scale_mode", "fixed")
    clean.setdefault("solvent_scale", 1.0)
    clean.setdefault("solvent_thickness", float(clean.get("capillary_thickness", 0.15) or 0.15))
    # Tasks saved before 6.21.0 had the fixed GC range 0.03-0.20; they keep it (the default is now 0.04-0.07).
    clean.setdefault("gc_q_min", 0.03)
    clean.setdefault("gc_q_max", 0.20)
    clean.pop("invariant_reference", None)  # option of the first, uncommitted 6.24.0 build; removed
    clean["saxs_group_names"] = [str(name) for name in clean.get("saxs_group_names") or []]
    choices = clean.get("population_choices") or {}
    clean["population_choices"] = (
        {str(key): str(value) for key, value in choices.items()} if isinstance(choices, dict) else {}
    )
    saved_cores = int(clean.get("cores", 0) or 0)
    cpu_count = max(1, os.cpu_count() or 1)
    if saved_cores <= 1 and cpu_count > 1:
        clean["cores"] = cpu_count
    return TaskSpec(**clean)


def save_queue(path: Path, tasks: list[TaskSpec]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([task_to_json(task) for task in tasks], indent=2), encoding="utf-8")
    tmp.replace(path)


def load_queue(path: Path) -> list[TaskSpec]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [task_from_json(item) for item in payload]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Queue file is corrupt and could not be loaded: {exc}") from exc


def preflight_task(task: TaskSpec) -> tuple[bool, str]:
    if task.analysis_h5_path:
        return False, "Recovered analysis HDF5 records are preview-only; create or edit a task to run a new reduction"
    expected = task.expected_files_per_detector
    problems: list[str] = []
    output_problem = _output_inside_raw_problem(task)
    if output_problem:
        problems.append(output_problem)
    for detector, count in _active_detector_counts(task):
        if task.has_selected_files(detector):
            if count != expected:
                problems.append(_file_count_problem(detector, count, task, selected=True))
        elif count == 0:
            problems.append(f"{detector}: no files")
        elif count < expected:
            problems.append(_file_count_problem(detector, count, task, selected=False))
        elif count % expected != 0:
            problems.append(_file_count_problem(detector, count, task, selected=False))
    poni_mask_values = [
        ("Pil300K PONI", task.pil300k_poni),
        ("Pil300K mask", task.pil300k_mask),
        ("Eig1M PONI", task.eig1m_poni),
        ("Eig1M mask", task.eig1m_mask),
    ]
    active = set(task.active_detectors())
    for label, value in poni_mask_values:
        if label.split()[0] not in active:
            continue
        problems.extend(_calibration_file_problems(label, value))
    if task.is_asaxs_mode() and not task.asaxs_pairs:
        problems.append("no ASAXS pairs")
    if not task.is_asaxs_mode() and not task.xanos_output_name():
        problems.append("SAXS sample name missing; enter it on the Samples & Finish page")
    if task.is_asaxs_mode():
        problems.extend(_group_role_problems(task))
        problems.extend(_pair_name_problems(task))
    if task.is_saxs_mode() and int(task.num_energies) != 1:
        problems.append(
            f"SAXS only uses 1 energy but this task has {task.num_energies}; "
            "open it in the Task Builder and save it again"
        )
    if problems:
        return False, "; ".join(problems)
    return True, "Ready"


def _first_raw_file(task: TaskSpec, detector: str) -> Path | None:
    """One raw file of *detector* (any: the detector does not move within a task)."""
    selected = task.detector_files(detector)
    if selected:
        return selected[0]
    try:
        with os.scandir(task.detector_dir(detector)) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(".h5"):
                    return Path(entry.path)
    except OSError:
        return None
    return None


def calibration_position_warnings(task: TaskSpec) -> list[str]:
    """Warnings for PONI files calibrated at another detector position than the task's data."""
    problems = []
    for detector in task.active_detectors():
        poni, _mask = _detector_calibration(task, detector)
        problem = calibration_position_problem(detector, poni, _first_raw_file(task, detector))
        if problem:
            problems.append(problem)
    return problems


def stitch_warnings(task: TaskSpec) -> list[str]:
    """Warnings for samples whose WAXS stitch factor is far from their solvent's."""
    if len(task.active_detectors()) < 2 or not task.asaxs_pairs:
        return []
    try:
        factors = stitch_factor_table(task.combined_h5_path())
    except OSError:
        return []
    pairs = [(pair.output_name, pair.sample_group, pair.solvent_group) for pair in task.asaxs_pairs]
    return [f"stitching: {problem}" for problem in stitch_ratio_problems(factors, pairs)]


def _calibration_file_problems(label: str, value: str) -> list[str]:
    path_text = str(value).strip()
    if not path_text:
        return [f"{label} missing"]
    path = Path(path_text).expanduser()
    if not path.exists():
        return [f"{label} missing: {path}"]
    if path.is_dir():
        return [f"{label} is a folder, choose a file: {path}"]
    if not path.is_file():
        return [f"{label} is not a readable file: {path}"]
    if "PONI" in label and path.suffix.lower() != ".poni":
        return [f"{label} must be a .poni file: {path}"]
    return []


def _active_detector_counts(task: TaskSpec) -> list[tuple[str, int]]:
    counts = {"Pil300K": task.pil300k_count, "Eig1M": task.eig1m_count}
    return [(detector, counts[detector]) for detector in task.active_detectors()]


def _file_count_problem(detector: str, count: int, task: TaskSpec, *, selected: bool) -> str:
    expected = task.expected_files_per_detector
    source = "selected" if selected else "found"
    base = (
        f"{detector}: {source} {count} files, but sequence "
        f"{task.num_energies} energies x {task.num_groups} groups x {task.num_frames} frames expects {expected}"
    )
    per_energy_group = int(task.num_energies) * int(task.num_groups)
    if per_energy_group > 0 and count > 0 and count % per_energy_group == 0:
        inferred_frames = count // per_energy_group
        if inferred_frames != task.num_frames:
            base += f"; set Frames to {inferred_frames}"
    return base


def output_folder_users(task: TaskSpec, others: Sequence[TaskSpec]) -> list[str]:
    """Other task names writing to *task*'s output folder: queued tasks, and earlier runs found on disk.

    Files not named after the task (ASWAXS format/<pair>, <detector>/groups, group_summary.csv)
    would be overwritten by whichever task runs last.
    """
    own = safe_name(task.task_name)
    folder = task.output_path
    users: dict[str, str] = {}
    for other in others:
        if other is task or not str(other.output_dir or "").strip():
            continue
        if other.output_path == folder and safe_name(other.task_name) != own:
            users.setdefault(safe_name(other.task_name), other.task_name)
    try:
        found = [path.name[: -len(ANALYSIS_SUFFIX)] for path in folder.glob(f"*{ANALYSIS_SUFFIX}")] if folder.is_dir() else []
    except OSError:
        found = []
    for name in found:
        if name and name != own:
            users.setdefault(name, name)
    return sorted(users.values())


def separate_output_dir(task: TaskSpec, previous_name: str | None = None) -> Path:
    """An output folder of *task*'s own, for when its current one is used by another task."""
    own = safe_name(task.task_name)
    folder = Path(task.output_dir).expanduser()
    resolved = task.output_path
    root = task.sample_root()
    if root is not None:
        base = task_output_dir(root, root.name)
        base_resolved = base.resolve()
        if resolved == base_resolved or base_resolved in resolved.parents:  # default layout: Extracted/<raw>[/<task>]
            candidate = task_output_dir(root, task.task_name)
            return candidate if candidate.resolve() != resolved else folder / own
    if previous_name and folder.name == safe_name(previous_name):
        return folder.parent / own  # the old task's own folder: a sibling for the new name
    return folder / own


def _pair_name_problems(task: TaskSpec) -> list[str]:
    """Output names that would only fail at the corrections step, after the whole reduction."""
    problems: list[str] = []
    cleaned: dict[str, str] = {}
    for pair in task.asaxs_pairs:
        name = str(pair.output_name)
        if ":" in name or "," in name:
            problems.append(f"ASAXS pair {name!r}: output name cannot contain ':' or ','")
            continue
        key = safe_name(name)  # same cleaning as aswaxs_sequence.safe_output_name
        if key in cleaned:
            problems.append(f"ASAXS pairs {cleaned[key]!r} and {name!r} give the same output name {key!r}")
        else:
            cleaned[key] = name
    return problems


# Roles whose group may also be a pair's solvent group (solid sample: no solvent, background = air/holder).
SOLVENT_MAY_REUSE_ROLES = frozenset({"Air", "Empty"})


def _group_role_problems(task: TaskSpec) -> list[str]:
    problems: list[str] = []
    role_groups = {
        "GC": task.gc_group,
        "Air": task.air_group,
        "Empty": task.empty_group,
    }
    seen: dict[int, str] = {}
    for role, group in role_groups.items():
        if group is None:
            continue
        if group < 1 or group > task.num_groups:
            problems.append(f"{role} group {group} is outside 1-{task.num_groups}")
        if group in seen:
            problems.append(f"{role} group {group} duplicates {seen[group]} group")
        else:
            seen[group] = role
    for pair in task.asaxs_pairs:
        for label, group in [("sample", pair.sample_group), ("solvent", pair.solvent_group)]:
            if group < 1 or group > task.num_groups:
                problems.append(f"ASAXS pair {pair.output_name}: {label} group {group} is outside 1-{task.num_groups}")
            # A solid sample's solvent is its background: the Air or Empty group may be reused.
            if group in seen and not (label == "solvent" and seen[group] in SOLVENT_MAY_REUSE_ROLES):
                problems.append(f"ASAXS pair {pair.output_name}: {label} group {group} is also {seen[group]} group")
        if pair.sample_group == pair.solvent_group:
            problems.append(f"ASAXS pair {pair.output_name}: sample and solvent are both group {pair.sample_group}")
    return problems


class _TaskWarnings:
    """Collect a task's warnings; each one also goes to the queue log."""

    def __init__(self, task: TaskSpec, log: Callable[[str], None]) -> None:
        self.task = task
        self.log = log
        self.items: list[str] = []
        self._older_noted: set[Path] = set()

    def add(self, text: str) -> None:
        self.items.append(text)
        self.log(f"{self.task.task_name}: warning: {text}")

    def extend(self, texts: Sequence[str]) -> None:
        for text in texts:
            self.add(text)

    def note_kept(self, path: Path, label: str) -> None:
        """Add the older-file note, prefixed with ``label``, once per file whose stages are kept."""
        if path in self._older_noted or analysis_file_state(path) is not FileState.OLDER:
            return
        self._older_noted.add(path)
        self.add(f"{label}: {OLDER_FILE_NOTE}")


def _stored_inputs_unreadable(label: str) -> str:
    return f"{label}: stored inputs unreadable; redo analysis to apply"


_CALIBRATION_HASH_KEYS = {"poni_sha256": "PONI file", "mask_sha256": "mask file"}


def _differences_except(stage: str, stored: Mapping, current: Mapping, skip: Sequence[str]) -> list[str]:
    """``record_differences`` for every key except ``skip`` (handled with their own wording)."""
    return record_differences(
        stage,
        {key: value for key, value in stored.items() if key not in skip},
        {key: value for key, value in current.items() if key not in skip},
    )


def _newer_file_warning(label: str) -> str:
    return f"{label} analysis file was written by newer FrameByFrame; redo analysis or update the software"


def run_task(
    task: TaskSpec,
    log: Callable[[str], None],
    should_stop: Callable[[], bool] | None = None,
    progress: Callable[[float, str], None] | None = None,
    *,
    redo: bool = False,
) -> list[str]:
    """Run one queued task, continuing from its analysis files; return the warnings.

    Finished stages are kept and never rewritten; a difference between a kept
    stage's input record and today's task settings becomes a warning. Only
    ``redo=True`` deletes the task's outputs first and rebuilds from raw.
    Only files that are not HDF5 at all are rebuilt; an HDF5 file that cannot be
    opened stops the task (``AnalysisFileError``) with nothing deleted. A finished
    combined file made with another detector set, or with ASAXS corrections for a
    SAXS-only task, is kept untouched with a warning and the task stops there.
    """
    should_stop = should_stop or (lambda: False)
    progress = progress or (lambda _fraction, _label: None)
    ok, message = preflight_task(task)
    if not ok:
        raise RuntimeError(message)
    task.output_path.mkdir(parents=True, exist_ok=True)
    warnings = _TaskWarnings(task, log)
    warnings.extend(calibration_position_warnings(task))
    if redo:
        progress(0.02, "Preparing restart")
        _prepare_restart_outputs(task, log)

    to_reduce, blocked = _plan_detector_reductions(task, warnings)
    combined = task.combined_h5_path()
    layout_differences = combined_layout_differences(task)
    if layout_differences:
        warnings.extend(layout_differences)
        log(
            f"{task.task_name}: {combined.name} kept as it is; detector reductions, "
            "combined stages and the ASWAXS-format export skipped"
        )
        progress(1.0, "Skipped: combined file made with other settings")
        return warnings.items
    if to_reduce:
        label = " + ".join(to_reduce)
        progress(0.05, f"Reducing {label}")
        log(f"{task.task_name}: reducing {label}")
        for detector in to_reduce:
            _clear_detector_output_records(task, detector)
        _run_detector_reducers_parallel(task, log, should_stop, progress, to_reduce)
    progress(0.83, "Finished detector reductions")
    if should_stop():
        raise RuntimeError("Stopped by user")
    warnings.extend(_energy_trend_warnings(task))
    warnings.extend(_monitor_offset_warnings(task))
    warnings.extend(_monitor_health_warnings(task))
    if blocked:
        log(f"{task.task_name}: later stages skipped; a detector analysis file was written by newer FrameByFrame")
        progress(1.0, "Skipped: newer analysis file")
        return warnings.items

    if analysis_file_state(combined) is FileState.NEWER:
        warnings.add(_newer_file_warning("combined"))
        log(f"{task.task_name}: combined stages skipped; {combined} was written by newer FrameByFrame")
        progress(1.0, "Skipped: newer analysis file")
        return warnings.items

    active = task.active_detectors()
    if len(active) == 1:
        combined_written = _ensure_single_detector_combined(task, active[0], to_reduce, warnings, log)
    else:
        progress(0.86, "Stitching detectors")
        combined_written = _ensure_stitched_combined(task, to_reduce, warnings, log)
    if should_stop():
        raise RuntimeError("Stopped by user")

    if not task.is_asaxs_mode():
        if combined_written or _xanos_dat_missing(task) or _saxs_dat_names_changed(task):
            written = export_analysis_h5_to_xanos_format(
                combined,
                saxs_output_name=task.xanos_output_name(),
                force_saxs=True,
                saxs_group_names=task.saxs_group_name_map(),
            )
            if not written:
                raise RuntimeError("No SAXS ASWAXS-format files were written.")
            removed = _remove_stale_saxs_dat(task, written)
            log(f"{task.task_name}: SAXS ASWAXS-format files written -> {_xanos_written_dir(written)}")
            if removed:
                log(f"{task.task_name}: removed {removed} SAXS file(s) left under old group names")
        else:
            log(f"{task.task_name}: SAXS ASWAXS-format files kept")
        progress(1.0, "Complete")
        log(f"{task.task_name}: SAXS-only reduction complete -> {combined}")
        return warnings.items

    progress(0.94, "Writing final ASAXS")
    corrections_written = _ensure_corrections(task, warnings, log)
    if not corrections_written and _xanos_dat_missing(task):
        written = export_analysis_h5_to_xanos_format(combined)
        if not written:
            raise RuntimeError("No ASWAXS-format files were written.")
        log(f"{task.task_name}: ASWAXS-format files written -> {_xanos_written_dir(written)}")
    progress(1.0, "Complete")
    log(f"{task.task_name}: complete -> {combined}")
    return warnings.items


def detector_raw_files(task: TaskSpec, detector: str) -> list[Path]:
    """The raw files the batch reducer uses for this detector, in reduction order.

    Selected files: sorted, as the queue writes them into the manifest. Folder
    mode: what ``aswaxs_sequence.create_manifest_from_sequence`` selects with the
    queue's ``--allow-extra-files --resume-mode first`` (the first N sorted files).
    """
    selected = sort_h5_files(task.detector_files(detector))
    if selected:
        return [path.expanduser().resolve() for path in selected]
    return collect_files(task.detector_dir(detector), task.pattern, 0)[: task.expected_files_per_detector]


def detector_reduction_record(task: TaskSpec, detector: str) -> dict:
    """The reduction input record the batch reducer writes for this task and detector."""
    from aswaxs_live.reduction.aswaxs_sequence import build_parser  # pylint: disable=import-outside-toplevel

    parser = build_parser()
    poni, mask = _detector_calibration(task, detector)
    return reduction_input_record(
        raw_files=detector_raw_files(task, detector),
        dataset_path=str(task.dataset_path),
        poni=str(poni),
        mask=str(mask),
        npt=int(task.npt),
        unit=str(task.unit),
        monitor_key=_detector_monitor_key(task, detector),
        num_energies=int(task.num_energies),
        num_groups=int(task.num_groups),
        num_frames=int(task.num_frames),
        outlier_zmax=float(parser.get_default("outlier_zmax")),
        delta_energy_percent=float(parser.get_default("delta_energy_percent")),
        energy_offset_ev=float(task.energy_offset_ev or 0.0),
        energy_trend_tolerance=float(parser.get_default("energy_trend_tolerance")),
        population_choices=task.detector_population_choices(detector),
        monitor_offset=monitor_offset_record(
            str(task.monitor_offset_mode or "off"),
            str(task.monitor_reference_key or "MonitorS"),
            _detector_monitor_offset(task, detector),
            int(parser.get_default("monitor_offset_min_frames")),
            float(parser.get_default("monitor_offset_min_ratio")),
        ),
    )


def _detector_monitor_offset(task: TaskSpec, detector: str) -> float:
    """The manual b0 of this detector's normalization monitor."""
    return float((task.pil300k_monitor_offset if detector == "Pil300K" else task.eig1m_monitor_offset) or 0.0)


def task_corrections_record(task: TaskSpec, upstream_stage: str, upstream_record: Mapping | None) -> dict:
    """The corrections input record for the settings ``run_task`` passes to the correction step."""
    return corrections_input_record(
        upstream_stage=upstream_stage,
        upstream_record=upstream_record,
        air_group=_optional_int(task.air_group),
        empty_group=_optional_int(task.empty_group),
        gc_group=_optional_int(task.gc_group),
        capillary_thickness=float(task.capillary_thickness),
        gc_thickness=float(task.gc_thickness),
        gc_q_range=list(task.gc_q_range),
        gc_reference=GC_REFERENCE,
        asaxs_pairs=[pair.cli_value() for pair in task.asaxs_pairs],
        subtract_fluorescence=False,
        solvent_scale=_solvent_scale_record(task),
        invariant=task.invariant_settings() if task.invariant_normalization else None,
    )


def _solvent_scale_record(task: TaskSpec) -> dict | None:
    """None for the pre-6.13 behaviour (fixed 1.0, or "none"), so older finished tasks show no difference."""
    if task.solvent_scale_mode == "none" or (task.solvent_scale_mode == "fixed" and float(task.solvent_scale) == 1.0):
        return None
    return task.solvent_scale_settings()


def _optional_int(value: int | None) -> int | None:
    return None if value is None else int(value)


def _detector_calibration(task: TaskSpec, detector: str) -> tuple[str, str]:
    if detector == "Pil300K":
        return task.pil300k_poni, task.pil300k_mask
    return task.eig1m_poni, task.eig1m_mask


def _plan_detector_reductions(task: TaskSpec, warnings: _TaskWarnings) -> tuple[list[str], bool]:
    """Return the detectors whose reduction must run, and whether a newer file blocks later stages."""
    to_reduce: list[str] = []
    blocked = False
    for detector in task.active_detectors():
        path = task.detector_analysis_h5_path(detector)
        if analysis_file_state(path) is FileState.NEWER:
            warnings.add(_newer_file_warning(detector))
            blocked = True
            continue
        state = stage_state(path, REDUCTION_GROUP)
        if state not in _KEPT_STATES:
            to_reduce.append(detector)
            continue
        warnings.log(f"{task.task_name}: {detector} reduction kept ({path.name})")
        warnings.note_kept(path, detector)
        if state is StageState.DONE:
            warnings.extend(_reduction_differences(task, detector, read_input_record(path, REDUCTION_GROUP)))
    return to_reduce, blocked


def _monitor_offset_warnings(task: TaskSpec) -> list[str]:
    """The monitor-offset warnings stored by each detector's reduction (newly reduced or kept)."""
    from aswaxs_live.reduction.monitor_offset import read_monitor_linearity  # pylint: disable=import-outside-toplevel

    lines: list[str] = []
    for detector in task.active_detectors():
        path = task.detector_analysis_h5_path(detector)
        try:
            if analysis_file_state(path) not in (FileState.CURRENT, FileState.OLDER):
                continue
        except Exception:  # pylint: disable=broad-except
            continue
        stored = read_monitor_linearity(path)
        if stored is not None:
            lines.extend(f"{detector} monitor offset: {line}" for line in stored.warnings)
    return lines


def _monitor_health_warnings(task: TaskSpec) -> list[str]:
    """Saturated / dead normalization-monitor warnings stored by each detector's reduction."""
    from aswaxs_live.reduction.monitor_health import read_monitor_health_warnings  # pylint: disable=import-outside-toplevel

    lines: list[str] = []
    for detector in task.active_detectors():
        path = task.detector_analysis_h5_path(detector)
        try:
            if analysis_file_state(path) not in (FileState.CURRENT, FileState.OLDER):
                continue
        except Exception:  # pylint: disable=broad-except
            continue
        lines.extend(f"{detector}: {line}" for line in read_monitor_health_warnings(path))
    return lines


def _energy_trend_warnings(task: TaskSpec) -> list[str]:
    """The energy-trend check's switched or flagged energies, per detector (newly reduced or kept)."""
    from aswaxs_live.reduction.aswaxs_sequence import read_energy_trend_flags  # pylint: disable=import-outside-toplevel

    lines: list[str] = []
    for detector in task.active_detectors():
        path = task.detector_analysis_h5_path(detector)
        try:
            if analysis_file_state(path) not in (FileState.CURRENT, FileState.OLDER):
                continue
        except Exception:  # pylint: disable=broad-except
            continue  # a busy or locked file: the other stages report it
        lines.extend(f"{detector} energy trend: {line}" for line in read_energy_trend_flags(path))
    return lines


def _reduction_differences(task: TaskSpec, detector: str, stored: Mapping | None) -> list[str]:
    try:
        current = detector_reduction_record(task, detector)
    except OSError as exc:
        return [f"{detector} reduction: could not read raw or calibration files to compare ({exc}); stage kept"]
    label = f"{detector} reduction"
    if stored is None:
        return [_stored_inputs_unreadable(label)]
    lines = [
        f"{label}: {name} changed since reduction; redo analysis to apply"
        for key, name in _CALIBRATION_HASH_KEYS.items()
        if stored.get(key) != current.get(key)
    ]
    return lines + _differences_except(label, stored, current, list(_CALIBRATION_HASH_KEYS))


def _layout_warning(made_with: str, task_says: str) -> str:
    return f"combined: file was made with {made_with}, task says {task_says}; redo analysis to apply"


def combined_layout_differences(task: TaskSpec) -> list[str]:
    """Warnings when the finished combined file was made with another detector set, or
    with ASAXS corrections while the task is SAXS-only; such a file is kept untouched.

    Empty when there is no finished combined result to protect (missing, not HDF5,
    newer, or only stages the task can add, e.g. corrections for a SAXS-only file).
    """
    combined = task.combined_h5_path()
    if analysis_file_state(combined) not in (FileState.CURRENT, FileState.OLDER):
        return []
    lines: list[str] = []
    made_with = _combined_detectors(task, combined)
    if made_with is not None and made_with != task.detector_label:
        lines.append(_layout_warning(made_with, task.detector_label))
    if not task.is_asaxs_mode() and any(stage_state(combined, group) in _KEPT_STATES for group in _ALL_CORRECTIONS_GROUPS):
        lines.append(_layout_warning("ASAXS corrections", "SAXS-only"))
    return lines


def _combined_detectors(task: TaskSpec, combined: Path) -> str | None:
    """The detector set of the combined file's finished result, or None when it holds none."""
    if stage_state(combined, STITCHING_GROUP) in _KEPT_STATES:
        return " + ".join(_DETECTORS)
    if stage_state(combined, REDUCTION_GROUP) not in _KEPT_STATES:
        return None
    detector = _combined_single_detector(task, combined)
    if detector is None:  # not recorded: it can only be said to differ from a two-detector task
        return "one detector" if len(task.active_detectors()) > 1 else None
    return detector


def _combined_single_detector(task: TaskSpec, combined: Path) -> str | None:
    """The detector a one-detector combined file was copied from.

    The reducer records its detector in the reduction parameters; files without it
    are matched to the detector analysis file whose reduction record they carry.
    """
    recorded = read_stage_parameter(combined, REDUCTION_GROUP, "detector")
    if recorded in _DETECTORS:
        return recorded
    stored = read_input_record(combined, REDUCTION_GROUP)
    if stored is None:
        return None
    matches = [
        detector
        for detector in _DETECTORS
        if read_input_record(task.detector_analysis_h5_path(detector), REDUCTION_GROUP) == stored
    ]
    return matches[0] if len(matches) == 1 else None


def _remove_partial_file(path: Path) -> None:
    """Remove a file this run created and could not finish (it reads unfinished if this fails)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _ensure_stitched_combined(
    task: TaskSpec,
    rerun_detectors: Sequence[str],
    warnings: _TaskWarnings,
    log: Callable[[str], None],
) -> bool:
    """Keep a finished stitching stage or stitch afresh; return True when the combined file was written."""
    combined = task.combined_h5_path()
    current = stitching_input_record(
        pil300k_reduction=read_input_record(task.detector_analysis_h5_path("Pil300K"), REDUCTION_GROUP),
        eig1m_reduction=read_input_record(task.detector_analysis_h5_path("Eig1M"), REDUCTION_GROUP),
        overlap_q_max=DEFAULT_OVERLAP_Q_MAX,
    )
    state = stage_state(combined, STITCHING_GROUP)
    if state in _KEPT_STATES:
        log(f"{task.task_name}: stitching kept ({combined.name})")
        warnings.note_kept(combined, "combined")
        sha_keys = {detector: f"{detector}_reduction_sha256" for detector in ("Pil300K", "Eig1M")}
        changed = set(rerun_detectors)
        other_differences: list[str] = []
        if state is StageState.DONE:
            stored = read_input_record(combined, STITCHING_GROUP)
            if stored is None:
                other_differences = [_stored_inputs_unreadable("stitching")]
            else:
                changed.update(detector for detector, key in sha_keys.items() if stored.get(key) != current[key])
                other_differences = _differences_except("stitching", stored, current, list(sha_keys.values()))
        for detector in sha_keys:
            if detector in changed:
                warnings.add(f"stitching: {detector} reduction changed since stitching; redo analysis to apply")
        warnings.extend(other_differences)
        return False

    log(f"{task.task_name}: stitching detector outputs")
    if combined.exists():
        combined.unlink()
    # The fresh file carries the format version before any stitched data, so a stitch
    # that stops halfway reads "stitching not done", never an older file's kept stage.
    create_empty_analysis_h5(combined)
    try:
        result = update_live_stitched_averages(
            task.detector_output_dir("Pil300K"),
            task.detector_output_dir("Eig1M"),
            combined_h5_path=combined,
            overlap_q_max=DEFAULT_OVERLAP_Q_MAX,
            # Detector files are named with safe_name(task_name); filter by that same name
            # (the raw task name can differ after cleaning, e.g. "AuNP (5 nm)").
            sample_names=[safe_name(task.task_name)],
        )
    except BaseException:
        _remove_partial_file(combined)
        raise
    if result is None:
        _remove_partial_file(combined)
        raise RuntimeError("No stitched output was produced.")
    mark_stage_done(combined, STITCHING_GROUP, "stitching", current)
    return True


def _ensure_single_detector_combined(
    task: TaskSpec,
    detector: str,
    rerun_detectors: Sequence[str],
    warnings: _TaskWarnings,
    log: Callable[[str], None],
) -> bool:
    """Keep the combined copy of a one-detector task or copy it afresh; return True when copied."""
    combined = task.combined_h5_path()
    state = stage_state(combined, REDUCTION_GROUP)
    if state in _KEPT_STATES:
        made_from = _combined_single_detector(task, combined) or detector
        log(f"{task.task_name}: combined {made_from} reduction kept ({combined.name}); stitching skipped")
        warnings.note_kept(combined, "combined")
        changed = detector in rerun_detectors
        stored_unreadable = False
        if state is StageState.DONE:
            stored = read_input_record(combined, REDUCTION_GROUP)
            detector_record = read_input_record(task.detector_analysis_h5_path(detector), REDUCTION_GROUP)
            stored_unreadable = stored is None
            changed = changed or (stored is not None and detector_record is not None and stored != detector_record)
        if changed:
            warnings.add(f"combined: {made_from} reduction changed since the combined copy; redo analysis to apply")
        if stored_unreadable:
            warnings.add(_stored_inputs_unreadable("combined"))
        return False
    log(f"{task.task_name}: copying {detector} reduction to the combined file; stitching skipped")
    _copy_detector_to_combined(task, detector)
    return True


def _corrections_groups(task: TaskSpec) -> list[str]:
    """Groups that together make the corrections stage, by detector mode."""
    if len(task.active_detectors()) == 1:
        return [ASAXS_OUTPUTS_GROUP]
    groups = [BACKGROUND_GROUP, ASAXS_OUTPUTS_GROUP]
    if task.gc_group is not None:
        groups.append(GC_GROUP)
    return groups


def _ensure_corrections(task: TaskSpec, warnings: _TaskWarnings, log: Callable[[str], None]) -> bool:
    """Keep finished corrections or write them (with their ASWAXS-format export); return True when written."""
    combined = task.combined_h5_path()
    active = task.active_detectors()
    if len(active) == 1:
        upstream_stage, upstream_group = "reduction", REDUCTION_GROUP
    else:
        upstream_stage, upstream_group = "stitching", STITCHING_GROUP
    current = task_corrections_record(task, upstream_stage, read_input_record(combined, upstream_group))
    groups = _corrections_groups(task)
    if all(stage_state(combined, group) in _KEPT_STATES for group in groups):
        log(f"{task.task_name}: corrections kept ({combined.name})")
        warnings.note_kept(combined, "combined")
        warnings.extend(stitch_warnings(task))
        warnings.extend(read_invariant_warnings(combined))
        if stage_state(combined, ASAXS_OUTPUTS_GROUP) is StageState.DONE:
            stored = read_input_record(combined, ASAXS_OUTPUTS_GROUP)
            if stored is None:
                warnings.add(_stored_inputs_unreadable("corrections"))
                return False
            if stored.get("upstream_sha256") != current["upstream_sha256"]:
                warnings.add(f"corrections: {upstream_stage} changed since corrections; redo analysis to apply")
            warnings.extend(_differences_except("corrections", stored, current, ["upstream_sha256"]))
        return False

    if len(active) == 1:
        log(f"{task.task_name}: writing final ASAXS and ASWAXS-format outputs from {active[0]}")
        _write_single_detector_asaxs_outputs(task, active[0])
    else:
        log(f"{task.task_name}: writing final ASAXS and ASWAXS-format outputs")
        if not write_stitched_asaxs_outputs(combined, _stitched_asaxs_settings(task)):
            raise RuntimeError("Stitched ASAXS output was not written.")
        warnings.extend(stitch_warnings(task))
    warnings.extend(read_invariant_warnings(combined))
    for group in groups:  # one history line for the stage, written with its last marker
        mark_stage_done(combined, group, "corrections", current, history=group == groups[-1])
    return True


def _stitched_asaxs_settings(task: TaskSpec) -> StitchedAsaxsSettings:
    return StitchedAsaxsSettings(
        num_groups=task.num_groups,
        sample_group=None,
        air_group=task.air_group,
        empty_group=task.empty_group,
        water_group=None,
        gc_group=task.gc_group,
        gc_reference_file=None,
        gc_q_range=task.gc_q_range,
        capillary_thickness=task.capillary_thickness,
        gc_thickness=task.gc_thickness,
        subtract_fluorescence=False,
        fluorescence_level=None,
        fluorescence_reference="latest",
        fluorescence_q_range=(0.8, 1.0),
        asaxs_pairs=tuple(pair.cli_value() for pair in task.asaxs_pairs),
        energy_offset_ev=float(task.energy_offset_ev or 0.0),
        solvent_scale_mode=task.solvent_scale_mode,
        solvent_scale=float(task.solvent_scale_settings()["solvent_scale"]),
        solvent_scale_q_range=task.solvent_scale_q_range,
        solvent_scale_exponent=float(task.solvent_scale_exponent),
        solvent_thickness=float(task.solvent_thickness),
        solvent_scale_sets_thickness=bool(task.solvent_scale_sets_thickness and task.solvent_scale_mode == "fit"),
        invariant_normalization=bool(task.invariant_normalization),
        invariant_q_range=task.invariant_settings()["invariant_q_range"],
    )


def _saxs_folder(task: TaskSpec) -> Path:
    """Where this SAXS output is written (``ASWAXS format/<name>``)."""
    return task.output_path / ASWAXS_FOLDER_NAME / _xanos_output_folder_name(task.xanos_output_name() or task.task_name)


def _saxs_dat_names_changed(task: TaskSpec) -> bool:
    """SAXS: a group was named, renamed or unnamed since its file was written (new or pre-6.27 folder)."""
    folder = format_output_folder(task.output_path, _xanos_output_folder_name(task.xanos_output_name() or task.task_name))
    if folder is None:
        return False
    present = {path.name for path in folder.glob("*_final.dat")}
    prefix = _xanos_output_folder_name(task.xanos_output_name() or task.task_name)
    names = task.saxs_group_name_map()
    for name in present:
        match = re.fullmatch(re.escape(prefix) + r"_(\d{3})(?:_(.+))?_final\.dat", name)
        if match is None:
            continue
        expected = names.get(int(match.group(1)))
        written = match.group(2)
        if (expected and _xanos_output_folder_name(expected) != written) or (not expected and written):
            return True
    return False


def _remove_stale_saxs_dat(task: TaskSpec, written: list[Path]) -> int:
    """Delete this SAXS output's group files that were not just written (old names)."""
    folder = _saxs_folder(task)
    keep = {path.resolve() for path in written}
    prefix = _xanos_output_folder_name(task.xanos_output_name() or task.task_name)
    pattern = re.compile(re.escape(prefix) + r"(_\d{3}(_.+)?)?_final\.dat")
    removed = 0
    for path in folder.glob("*_final.dat"):
        if path.resolve() not in keep and pattern.fullmatch(path.name):
            path.unlink()
            removed += 1
    return removed


def _xanos_dat_missing(task: TaskSpec) -> bool:
    """True when one of this task's outputs has no .dat file, in ``ASWAXS format`` nor in the
    ``XAnos format`` folder of results written before 6.27.0 (those are kept, not re-exported)."""
    return any(format_output_folder(task.output_path, name) is None for name in _task_xanos_folder_names(task))


def task_format_dat_files(task: TaskSpec) -> list[Path]:
    """The task's final .dat files (one folder per output, not the solvent/empty/air subfolders).

    Each output is taken from ``ASWAXS format/<name>``, else from the pre-6.27 ``XAnos format/<name>``,
    never from both. When no output folder is found, every .dat file under those folders is returned.
    """
    if task.is_asaxs_mode() and task.asaxs_pairs:
        names = [pair.output_name for pair in task.asaxs_pairs]
    else:
        names = [task.xanos_output_name() or task.task_name]
    files: list[Path] = []
    seen: set[Path] = set()
    for name in names:
        for candidate in dict.fromkeys((_xanos_output_folder_name(name), str(name))):
            folder = format_output_folder(task.output_path, candidate)
            if folder is None:
                continue
            if folder not in seen:
                seen.add(folder)
                files.extend(path for path in sorted(folder.glob("*.dat")) if path.is_file())
            break
    if not files:
        for base in FORMAT_FOLDER_NAMES:
            root = task.output_path / base
            if root.is_dir():
                files.extend(path for path in sorted(root.rglob("*.dat")) if path.is_file())
            if files:
                break
    return files


def record_task_run_timing(task: TaskSpec, elapsed_seconds: float, finished_at: str) -> None:
    """Store the task description and latest full-task wall time in /entry/task."""
    path = task.combined_h5_path()
    if not path.is_file() or analysis_file_state(path) in (FileState.NEWER, FileState.UNREADABLE):
        return
    if combined_layout_differences(task):  # made with other settings: kept untouched until a redo
        return
    write_task_record(path, _task_summary(task, elapsed_seconds, finished_at))


def _task_summary(task: TaskSpec, elapsed_seconds: float, finished_at: str) -> dict[str, object]:
    return {
        "workflow": "offline_queue",
        "task_name": task.task_name,
        "reduction_mode": task.reduction_mode,
        "detector_mode": task.detector_mode,
        "detectors": list(task.active_detectors()),
        "sequence": {
            "num_energies": int(task.num_energies),
            "num_groups": int(task.num_groups),
            "num_frames": int(task.num_frames),
        },
        "sample_roles": _task_sample_roles(task),
        "thickness": {
            "capillary_thickness": float(task.capillary_thickness),
            "gc_thickness": float(task.gc_thickness),
            "gc_q_range": list(task.gc_q_range),
        },
        "solvent_scale": task.solvent_scale_settings(),
        "invariant_normalization": task.invariant_settings(),
        "energy": {
            "source": "Mono_Energy metadata of each raw frame",
            "energy_offset_ev": float(task.energy_offset_ev or 0.0),
            # Pairs with their own total offset (applied to the sample and its solvent/Air/GC/Empty).
            "sample_energy_offsets_ev": {
                pair.output_name: float(pair.energy_offset_ev)
                for pair in task.asaxs_pairs
                if pair.energy_offset_ev is not None
            },
        },
        "calibration": {
            "pil300k_poni": task.pil300k_poni,
            "pil300k_mask": task.pil300k_mask,
            "pil300k_monitor_key": task.pil300k_monitor_key,
            "eig1m_poni": task.eig1m_poni,
            "eig1m_mask": task.eig1m_mask,
            "eig1m_monitor_key": task.eig1m_monitor_key,
            "monitor_offset_mode": task.monitor_offset_mode,
            "monitor_reference_key": task.monitor_reference_key,
            "pil300k_monitor_offset": float(task.pil300k_monitor_offset),
            "eig1m_monitor_offset": float(task.eig1m_monitor_offset),
            "npt": int(task.npt),
            "unit": task.unit,
        },
        "timing": {
            "last_run_seconds": float(elapsed_seconds),
            "last_run_finished_at": finished_at,
            "scope": "full task: preparation, detector reduction, QC, averaging, finalization, stitching, and export",
        },
    }


def _task_sample_roles(task: TaskSpec) -> dict[str, object]:
    """What each group is. SAXS only: the group sample names; it has no GC, air or empty group."""
    roles = task.role_groups()
    record: dict[str, object] = {
        "gc_group": roles.get("GC"),
        "air_group": roles.get("air"),
        "empty_group": roles.get("empty"),
        "asaxs_pairs": [asdict(pair) for pair in task.asaxs_pairs] if task.is_asaxs_mode() else [],
    }
    if task.is_saxs_mode():
        record["saxs_output_name"] = task.xanos_output_name()
        record["saxs_group_names"] = task.saxs_group_name_list()
    return record


def _xanos_written_dir(written: list[Path]) -> Path | str:
    for path in written:
        if path.suffix.lower() == ".dat":
            return path.parent
    return written[0].parent if written else "unknown"


def _output_inside_raw_problem(task: TaskSpec) -> str | None:
    try:
        output = task.output_path
    except OSError:
        return "invalid output folder"
    for root in task.raw_source_roots():
        try:
            output.relative_to(root)
        except ValueError:
            continue
        return f"output folder is inside raw data folder: {output}"
    return None


def _prepare_restart_outputs(task: TaskSpec, log: Callable[[str], None]) -> None:
    """Clear queue-level derived outputs before a deliberate GUI restart run."""
    removed_root = _clear_task_output_records(task)
    if removed_root:
        log(f"{task.task_name}: restart removed {removed_root} previous task-level output record(s)")
    for detector in ("Pil300K", "Eig1M"):
        removed = _clear_detector_output_records(task, detector)
        if removed:
            log(f"{task.task_name}: restart removed {removed} previous {detector} output record(s)")


def _clear_detector_output_records(task: TaskSpec, detector: str) -> int:
    """Remove current-task detector outputs so stitching cannot pick up stale HDF5."""
    output_dir = task.detector_output_dir(detector)
    if not output_dir.exists():
        return 0
    removed = 0
    current_task_files = [
        task.detector_analysis_h5_path(detector),
        output_dir / f"{safe_name(task.task_name)}_{detector}_analysis.hdf5",
        output_dir / f"{safe_name(task.task_name)}_{detector}_selected_manifest.csv",
    ]
    for path in current_task_files:
        if path.is_file():
            path.unlink()
            removed += 1
    shared_run_files = [
        "live_events.jsonl",
        "live_replay_manifest.csv",
        "live_sequence_manifest.csv",
        "group_summary.csv",
    ]
    for name in shared_run_files:
        path = output_dir / name
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def _copy_detector_to_combined(task: TaskSpec, detector: str) -> None:
    """One-detector tasks: the combined file starts as a copy of the detector file (markers included)."""
    detector_h5 = task.detector_analysis_h5_path(detector)
    if not detector_h5.is_file():
        raise RuntimeError(f"No {detector} analysis HDF5 was produced.")
    task.output_path.mkdir(parents=True, exist_ok=True)
    combined_h5 = task.combined_h5_path()
    if combined_h5.exists():
        combined_h5.unlink()
    shutil.copy2(detector_h5, combined_h5)


def _write_single_detector_asaxs_outputs(task: TaskSpec, detector: str) -> None:
    """Write corrections and the ASWAXS-format export into the combined copy of a one-detector task."""
    combined_h5 = task.combined_h5_path()
    averages = read_detector_group_averages(combined_h5, detector)
    if not averages:
        raise RuntimeError(f"No {detector} group-average curves were found for final ASAXS output.")

    from aswaxs_live.reduction.aswaxs_sequence import (  # pylint: disable=import-outside-toplevel
        _write_legacy_final_group,
        _write_named_asaxs_outputs,
    )
    from aswaxs_live.reduction.live import build_final_outputs_for_h5, load_reduction_core  # pylint: disable=import-outside-toplevel

    args = SimpleNamespace(
        sample_group=None,
        air_group=task.air_group,
        empty_group=task.empty_group,
        water_group=None,
        gc_group=task.gc_group,
        gc_reference_file=None,
        gc_q_range=task.gc_q_range,
        capillary_thickness=task.capillary_thickness,
        gc_thickness=task.gc_thickness,
        subtract_fluorescence=False,
        fluorescence_level=None,
        fluorescence_reference="latest",
        fluorescence_q_range=(0.8, 1.0),
        asaxs_pair=[pair.cli_value() for pair in task.asaxs_pairs],
        energy_offset_ev=float(task.energy_offset_ev or 0.0),
        **task.solvent_scale_settings(),
        **task.invariant_settings(),
        asaxs_extraction_plan=None,
        asaxs_output_name=None,
        write_text_output=False,
    )
    outputs = build_final_outputs_for_h5(load_reduction_core(), averages, args, task.output_path)
    if not outputs:
        raise RuntimeError(f"No final ASAXS output was produced for {detector}.")
    _write_named_asaxs_outputs(combined_h5, outputs)
    _write_legacy_final_group(combined_h5, outputs)
    written = export_analysis_h5_to_xanos_format(combined_h5)
    if not written:
        raise RuntimeError("No ASWAXS-format files were written.")


def _clear_task_output_records(task: TaskSpec) -> int:
    """Remove top-level derived task records from the task output folder."""
    output_dir = task.output_path
    if not output_dir.exists():
        return 0
    removed = 0
    for path in (task.combined_h5_path(), output_dir / f"{safe_name(task.task_name)}_analysis.hdf5"):
        if path.is_file():
            path.unlink()
            removed += 1
    _ensure_current_pair_xanos_outputs_writable(output_dir, task)
    return removed


def _ensure_current_pair_xanos_outputs_writable(output_dir: Path, task: TaskSpec) -> None:
    """Verify existing ASWAXS-format .dat exports can be overwritten on restart.

    Only ``ASWAXS format`` is written; files in a pre-6.27 ``XAnos format`` folder are left as they are.
    """
    xanos_dir = output_dir / ASWAXS_FOLDER_NAME
    if not xanos_dir.exists() or not xanos_dir.is_dir():
        return
    for output_name in _task_xanos_folder_names(task):
        folder = xanos_dir / output_name
        if folder.exists() and folder.is_dir():
            _check_dat_files_writable(folder)


def _task_xanos_folder_names(task: TaskSpec) -> list[str]:
    """This task's folders under ``ASWAXS format`` (sibling tasks may share the output folder)."""
    if task.is_asaxs_mode():
        names = {_xanos_output_folder_name(pair.output_name) for pair in task.asaxs_pairs}
    else:
        names = {_xanos_output_folder_name(task.xanos_output_name() or task.task_name)}
    return sorted(names)


def _check_dat_files_writable(folder: Path) -> None:
    locked = [path for path in folder.rglob("*.dat") if path.is_file() and not os.access(path, os.W_OK)]
    if locked:
        examples = ", ".join(str(path) for path in locked[:3])
        suffix = "" if len(locked) <= 3 else f", and {len(locked) - 3} more"
        raise PermissionError(f"Cannot overwrite existing ASWAXS-format .dat file(s): {examples}{suffix}")


def _xanos_output_folder_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip())
    return cleaned.strip("._") or "sample"


def _run_detector_reducers_parallel(
    task: TaskSpec,
    log: Callable[[str], None],
    should_stop: Callable[[], bool],
    progress: Callable[[float, str], None],
    detectors: Sequence[str],
) -> None:
    """Run the batch reducer subprocess for each detector in ``detectors``, in parallel."""
    detector_specs = [(detector, *_detector_calibration(task, detector)) for detector in detectors]
    total_jobs = max(1, min(int(task.cores), os.cpu_count() or 1))
    jobs_per_detector = max(1, total_jobs // len(detector_specs))
    processes: dict[str, subprocess.Popen[str]] = {}
    output_lines: dict[str, list[str]] = {}
    reader_threads: dict[str, threading.Thread] = {}
    stopped = False
    try:
        monitors: dict[str, _EventLogFrameMonitor] = {}
        detector_fractions: dict[str, float] = {detector: 0.0 for detector, _poni, _mask in detector_specs}
        reduction_started_at = time.monotonic()
        frame_rate = _SmoothedFrameRate(reduction_started_at)
        last_finalize_progress = 0.0
        for detector, poni, mask in detector_specs:
            if should_stop():
                raise RuntimeError("Stopped by user")
            calibration_problems = [
                *_calibration_file_problems(f"{detector} PONI", poni),
                *_calibration_file_problems(f"{detector} mask", mask),
            ]
            if calibration_problems:
                raise RuntimeError("; ".join(calibration_problems))
            output_dir = task.detector_output_dir(detector)
            output_dir.mkdir(parents=True, exist_ok=True)
            monitors[detector] = _EventLogFrameMonitor(
                output_dir / "live_events.jsonl",
                task.expected_files_per_detector,
                detector,
            )
            cmd = _detector_batch_command(task, detector, poni, mask, output_dir, jobs_per_detector)
            log(f"{task.task_name}: starting {detector} batch reducer with {jobs_per_detector} worker(s)")
            processes[detector] = subprocess.Popen(
                cmd,
                cwd=PROJECT_DIR,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=_subprocess_env(),
            )
            output_lines[detector] = []
            reader = threading.Thread(
                target=_collect_subprocess_output,
                args=(processes[detector], output_lines[detector], monitors[detector]),
                daemon=True,
            )
            reader.start()
            reader_threads[detector] = reader
        finished: set[str] = set()
        outputs: dict[str, str] = {}
        while len(finished) < len(processes):
            if should_stop():
                stopped = True
                for process in processes.values():
                    _terminate_process_tree(process)
            for detector, process in list(processes.items()):
                if detector in finished or process.poll() is None:
                    continue
                process.wait()
                if detector in reader_threads:
                    reader_threads[detector].join(timeout=2)
                outputs[detector] = "".join(output_lines.get(detector, []))
                finished.add(detector)
                detector_fractions[detector] = 1.0
                if detector in monitors:
                    monitors[detector].reduced_frames = monitors[detector].expected_frames
                total_fraction = sum(detector_fractions.values()) / max(1, len(detector_fractions))
                label = _frame_progress_label(monitors, frame_rate, prefix=f"Finished {detector}")
                detector_progress = 0.05 + 0.75 * total_fraction
                if all(fraction >= 1.0 for fraction in detector_fractions.values()):
                    detector_progress = max(detector_progress, 0.82)
                progress(detector_progress, label)
            saw_frame_update = False
            if not stopped:
                for detector, monitor in monitors.items():
                    if detector in finished:
                        continue
                    update = monitor.poll()
                    if update is None:
                        continue
                    detector_fraction, _label = update
                    detector_fractions[detector] = detector_fraction
                    saw_frame_update = True
                if saw_frame_update:
                    total_fraction = sum(detector_fractions.values()) / max(1, len(detector_fractions))
                    progress(0.05 + 0.75 * total_fraction, _frame_progress_label(monitors, frame_rate))
            all_frames_reduced = all(fraction >= 1.0 for fraction in detector_fractions.values())
            if all_frames_reduced and len(finished) < len(processes):
                now = time.monotonic()
                if now - last_finalize_progress >= 5.0:
                    last_finalize_progress = now
                    running = [detector for detector in processes if detector not in finished]
                    progress(
                        0.82,
                        _frame_progress_label(
                            monitors,
                            frame_rate,
                            prefix=f"Finalizing detector output ({', '.join(running)})",
                        ),
                    )
            if stopped:
                break
            try:
                time.sleep(0.2)
            except KeyboardInterrupt:
                stopped = True
                for process in processes.values():
                    _terminate_process_tree(process)
        for detector, process in processes.items():
            if detector not in outputs:
                process.wait()
                if detector in reader_threads:
                    reader_threads[detector].join(timeout=2)
                outputs[detector] = "".join(output_lines.get(detector, []))
            for line in outputs[detector].splitlines()[-60:]:
                log(f"  [{detector}] {line}")
            if stopped:
                continue
            if process.returncode != 0:
                raise RuntimeError(_subprocess_failure_message(detector, process.returncode, outputs[detector]))
    except Exception:
        for process in processes.values():
            _terminate_process_tree(process)
        raise
    if stopped:
        raise RuntimeError("Stopped by user")


def _collect_subprocess_output(process: subprocess.Popen[str], lines: list[str], monitor: "_EventLogFrameMonitor") -> None:
    if process.stdout is None:
        return
    for line in process.stdout:
        lines.append(line)
        monitor.observe_output_line(line)


def _subprocess_failure_message(detector: str, returncode: int | None, output: str) -> str:
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    tail = "\n".join(lines[-120:])
    if not tail:
        tail = "(no reducer output captured)"
    return (
        f"{detector} reducer failed with exit code {returncode}.\n\n"
        f"Last reducer output:\n{tail}"
    )


def _frame_progress_label(
    monitors: dict[str, "_EventLogFrameMonitor"],
    rate_estimator: _SmoothedFrameRate,
    *,
    prefix: str = "Reducing frames",
) -> str:
    reduced = sum(min(monitor.reduced_frames, monitor.expected_frames) for monitor in monitors.values())
    expected = sum(monitor.expected_frames for monitor in monitors.values())
    rate = rate_estimator.update(reduced)
    eta = "calculating"
    if rate > 0 and reduced < expected:
        eta = _format_duration((expected - reduced) / rate)
    elif expected > 0 and reduced >= expected:
        eta = "0s"
    detector_parts = [
        f"{detector} {min(monitor.reduced_frames, monitor.expected_frames)}/{monitor.expected_frames}"
        for detector, monitor in monitors.items()
    ]
    rate_text = f", {rate:.1f} frames/s" if rate > 0 else ""
    detector_text = f" ({'; '.join(detector_parts)})" if detector_parts else ""
    return f"{prefix}: {reduced}/{expected} frames, ETA {eta}{rate_text}{detector_text}"


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _detector_batch_command(
    task: TaskSpec,
    detector: str,
    poni: str,
    mask: str,
    output_dir: Path,
    jobs: int,
) -> list[str]:
    source_args = _detector_batch_source_args(task, detector, output_dir)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "aswaxs_live.reduction.aswaxs_sequence",
        "--num-energies",
        str(task.num_energies),
        "--num-groups",
        str(task.num_groups),
        "--num-frames",
        str(task.num_frames),
        "--no-prompt",
        "--output-dir",
        str(output_dir),
        "--detector",
        detector,
        "--poni",
        str(poni),
        "--mask",
        str(mask),
        "--dataset-path",
        task.dataset_path,
        "--monitor-key",
        _detector_monitor_key(task, detector),
        "--npt",
        str(task.npt),
        "--jobs",
        str(max(1, int(jobs))),
        "--unit",
        task.unit,
        "--analysis-h5",
        str(task.detector_analysis_h5_path(detector)),
    ]
    if task.energy_offset_ev:
        cmd.extend(["--energy-offset-ev", repr(float(task.energy_offset_ev))])
    if str(task.monitor_offset_mode or "off") != "off":
        cmd.extend(["--monitor-offset-mode", str(task.monitor_offset_mode)])
        cmd.extend(["--monitor-reference-key", str(task.monitor_reference_key or "MonitorS")])
        if task.monitor_offset_mode == "manual":
            cmd.extend(["--monitor-offset", repr(_detector_monitor_offset(task, detector))])
    for choice in task.detector_population_choices(detector):
        cmd.extend(["--population-choice", choice])
    cmd[4:4] = source_args
    return cmd


def _detector_monitor_key(task: TaskSpec, detector: str) -> str:
    if detector == "Pil300K":
        return str(task.pil300k_monitor_key or "SPDS").strip() or "SPDS"
    if detector == "Eig1M":
        return str(task.eig1m_monitor_key or "WPDS").strip() or "WPDS"
    return "SPDS"


class _EventLogFrameMonitor:
    def __init__(self, event_log_path: Path, expected_frames: int, detector: str) -> None:
        self.event_log_path = event_log_path
        self.expected_frames = max(1, int(expected_frames))
        self.detector = detector
        self.offset = 0
        self.reduced_frames = 0
        self.worker_frames: dict[str, int] = {}
        self._changed = False
        self._lock = threading.Lock()

    def observe_output_line(self, line: str) -> None:
        match = REDUCED_FRAME_RE.search(line)
        if match is None:
            return
        label = match.group("label") or "main"
        done = int(match.group("done"))
        with self._lock:
            if done <= self.worker_frames.get(label, 0):
                return
            self.worker_frames[label] = done
            self.reduced_frames = min(self.expected_frames, sum(self.worker_frames.values()))
            self._changed = True

    def poll(self) -> tuple[float, str] | None:
        with self._lock:
            if self._changed:
                self._changed = False
                fraction = min(1.0, self.reduced_frames / self.expected_frames)
                return fraction, f"Reducing {self.detector}: {self.reduced_frames}/{self.expected_frames} frames"
        if not self.event_log_path.exists():
            return None
        try:
            with self.event_log_path.open("r", encoding="utf-8") as handle:
                handle.seek(self.offset)
                lines = handle.readlines()
                self.offset = handle.tell()
        except OSError:
            return None
        changed = False
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "frame_reduced_1d":
                with self._lock:
                    self.reduced_frames += 1
                changed = True
        if not changed:
            return None
        with self._lock:
            fraction = min(1.0, self.reduced_frames / self.expected_frames)
            reduced = self.reduced_frames
        return fraction, f"Reducing {self.detector}: {reduced}/{self.expected_frames} frames"


def _detector_source_args(task: TaskSpec, detector: str, output_dir: Path) -> list[str]:
    selected = sort_h5_files(task.detector_files(detector))
    if selected:
        manifest = _write_selected_file_manifest(task, detector, selected, output_dir)
        return ["--manifest", str(manifest)]
    return [
        "--watch-dir",
        str(task.detector_dir(detector)),
        "--pattern",
        task.pattern,
        "--once",
    ]


def _detector_batch_source_args(task: TaskSpec, detector: str, output_dir: Path) -> list[str]:
    selected = sort_h5_files(task.detector_files(detector))
    if selected:
        manifest = _write_selected_file_manifest(task, detector, selected, output_dir)
        return ["--manifest", str(manifest)]
    return [
        "--data-dir",
        str(task.detector_dir(detector)),
        "--pattern",
        task.pattern,
        "--allow-extra-files",
        "--resume-mode",
        "first",
    ]


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    src_dir = str(PROJECT_DIR / "src")
    existing = env.get("PYTHONPATH", "")
    paths = [src_dir]
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _write_selected_file_manifest(task: TaskSpec, detector: str, selected: list[Path], output_dir: Path) -> Path:
    from aswaxs_live.reduction.sequence import build_sequence_map, write_manifest  # pylint: disable=import-outside-toplevel

    expected = task.expected_files_per_detector
    if len(selected) != expected:
        raise RuntimeError(f"{detector}: selected {len(selected)} HDF5 files, expected {expected}.")
    manifest_path = output_dir / f"{safe_name(task.task_name)}_{detector}_selected_manifest.csv"
    items = build_sequence_map(selected, task.num_energies, task.num_groups, task.num_frames)
    return write_manifest(items, manifest_path)


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if sys.platform.startswith("win"):
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    else:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
