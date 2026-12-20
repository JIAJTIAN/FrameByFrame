"""A finished online plan becomes a reduction task that Needs Attention (6.26.0, Qt-free).

Inputs: the online reducer's record of the plan (the raw files it received per detector, the
stop status, the online PONI/mask/monitor), the plan's line in EasyBluesky's
``plans_log.jsonl`` (positions, frames, sample name, scan number, exit status) and a
sample-stage positions CSV whose rows match the logged coordinates (names, roles). Output: a
TaskSpec plus the attention lines that say what is missing or unchecked. Raw files are only
listed, never opened; the log and the CSVs are only read.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from aswaxs_live.workflows.positions_csv import PositionRow, PositionsTable, match_positions, read_positions_csv
from aswaxs_live.workflows.queue import sort_h5_files
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec, default_monitor_key, task_output_dir

DETECTORS = ("Pil300K", "Eig1M")
PLANS_LOG_NAME = "plans_log.jsonl"
SCAN_FILE_RE = re.compile(r"^(?P<sample>.+)_S_(?P<scan>\d+)_(?P<frame>\d+)\.h5$", re.IGNORECASE)
TASK_SCAN_RE = re.compile(r"_S(?P<scan>\d{4,})$")
FINAL_LINE = "added automatically when the plan finished: review it before running"
_STATUS_WORDS = {"fail": "failed", "failed": "failed", "abort": "aborted", "aborted": "aborted"}


@dataclass
class FinishedPlan:
    """What the online reducer knows about one finished plan."""

    files: dict[str, list[str]] = field(default_factory=dict)  # detector -> raw files received, in order
    scan_id: str = ""  # Bluesky start-document scan_id (not always the raw-file scan number)
    run_uid: str = ""
    exit_status: str = ""  # from the stop document
    setup: dict[str, dict[str, str]] = field(default_factory=dict)  # detector -> poni / mask / monitor


@dataclass
class PlanScan:
    """Which raw folder and scan a plan wrote, from its raw file names."""

    sample_root: Path
    sample_name: str
    scan_number: int | None
    files: dict[str, list[str]]  # received files of this scan, per detector
    notes: list[str] = field(default_factory=list)

    @property
    def task_name(self) -> str:
        if self.scan_number is None:
            return self.sample_name
        return f"{self.sample_name}_S{self.scan_number:04d}"

    @property
    def experiment_dir(self) -> Path:
        return self.sample_root.parent

    @property
    def plans_log_path(self) -> Path:
        return self.experiment_dir / PLANS_LOG_NAME

    @property
    def key(self) -> tuple[str, int | None]:
        return (_folder_key(self.sample_root), self.scan_number)


def _folder_key(path: Path | str) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _sample_root_of(path: Path) -> Path:
    parent = path.parent
    return parent.parent if parent.name in DETECTORS else parent


def _clean(line: str) -> str:
    """Attention lines are joined with ';' in task.message."""
    return str(line).replace(";", ",").strip()


# ------------------------------------------------------------------ scan identity


def plan_scan(plan: FinishedPlan) -> PlanScan | None:
    """Raw folder, sample name and scan number from the received file names; None without files."""
    parsed: list[tuple[str, Path, str | None, int | None]] = []
    for detector in DETECTORS:
        for text in plan.files.get(detector, []):
            path = Path(text)
            match = SCAN_FILE_RE.match(path.name)
            if match:
                parsed.append((detector, path, match["sample"], int(match["scan"])))
            else:
                parsed.append((detector, path, None, None))
    if not parsed:
        return None
    notes: list[str] = []
    numbered = [item for item in parsed if item[3] is not None]
    if numbered:
        scans = Counter(item[3] for item in numbered)
        scan_number = scans.most_common(1)[0][0]
        others = [f"S{scan:04d} ({count} files)" for scan, count in sorted(scans.items()) if scan != scan_number]
        if others:
            notes.append(f"files of other scans received in this plan were left out: {', '.join(others)}")
        chosen = [item for item in numbered if item[3] == scan_number]
        sample_name = Counter(item[2] for item in chosen).most_common(1)[0][0] or ""
    else:
        scan_number = int(plan.scan_id) if str(plan.scan_id).isdigit() else None
        notes.append("raw file names carry no _S_NNNN_ scan number: scan id taken from the start document")
        chosen = parsed
        sample_name = ""
    roots = Counter(_sample_root_of(item[1]) for item in chosen)
    sample_root = roots.most_common(1)[0][0]
    if len(roots) > 1:
        notes.append(f"files of this scan are in {len(roots)} folders: {sample_root} used")
    files = {
        detector: [str(item[1]) for item in chosen if item[0] == detector and _sample_root_of(item[1]) == sample_root]
        for detector in DETECTORS
    }
    return PlanScan(sample_root, sample_name or sample_root.name, scan_number, files, notes)


def disk_scan_files(sample_root: Path, detector: str, sample_name: str, scan_number: int | None) -> list[str]:
    """This scan's raw files in the detector folder, sorted (only listed, never opened)."""
    if scan_number is None:
        return []
    folder = Path(sample_root) / detector
    found = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                match = SCAN_FILE_RE.match(entry.name)
                if match and match["sample"] == sample_name and int(match["scan"]) == scan_number and entry.is_file():
                    found.append(entry.path)
    except OSError:
        return []
    return [str(path) for path in sort_h5_files(found)]


# ------------------------------------------------------------------ plans_log.jsonl


def read_plans_log(path: Path | str) -> list[dict]:
    """Entries of plans_log.jsonl, oldest first; unreadable lines (one being written) are skipped."""
    entries: list[dict] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    entries.append(value)
    except OSError:
        return []
    return entries


def _md(entry: Mapping) -> Mapping:
    kwargs = entry.get("kwargs") if isinstance(entry.get("kwargs"), Mapping) else {}
    md = kwargs.get("md") if isinstance(kwargs.get("md"), Mapping) else {}
    return md


def _entry_scan(entry: Mapping) -> int | None:
    for value in (entry.get("scan_num"), _md(entry).get("scan_num")):
        try:
            return int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    return None


def _entry_sample(entry: Mapping) -> str:
    return str(_md(entry).get("sample_name", "") or "")


def find_plan_log_entry(
    entries: Sequence[Mapping], scan: PlanScan, run_uid: str = "", *, scan_fallback: bool = True
) -> tuple[dict | None, list[str]]:
    """The plan's log entry: by run uid, else (scan_fallback) by scan number and sample name, latest first.

    When the entry and the raw file names disagree, the raw file names are kept and a note says so.
    """
    entry = None
    if run_uid:
        hits = [item for item in entries if run_uid in (item.get("run_uids") or [])]
        entry = hits[-1] if hits else None
    if entry is None and scan_fallback and scan.scan_number is not None:
        same_scan = [item for item in entries if _entry_scan(item) == scan.scan_number]
        exact = [item for item in same_scan if _entry_sample(item) == scan.sample_name]
        entry = (exact or same_scan or [None])[-1]
    if entry is None:
        return None, []
    notes = []
    logged_sample, logged_scan = _entry_sample(entry), _entry_scan(entry)
    if (logged_sample and logged_sample != scan.sample_name) or (
        logged_scan is not None and scan.scan_number is not None and logged_scan != scan.scan_number
    ):
        notes.append(
            f"plan log says sample {logged_sample!r} scan {logged_scan}, the raw files say "
            f"{scan.sample_name!r} scan {scan.scan_number}: raw file names used"
        )
    return dict(entry), notes


def logged_positions(entry: Mapping | None) -> dict[str, list]:
    """Motor name -> logged list, from args = [energy motor, motor, [values], motor, [values], ...]."""
    args = list((entry or {}).get("args") or [])
    lists: dict[str, list] = {}
    index = 0
    while index < len(args):
        item = args[index]
        if isinstance(item, str) and index + 1 < len(args) and isinstance(args[index + 1], list):
            lists[item] = list(args[index + 1])
            index += 2
        else:
            index += 1
    return lists


# ------------------------------------------------------------------ positions CSV -> roles


@dataclass
class _GroupInfo:
    name: str
    role: str
    solvent_group: int  # 0 = nearest Solvent


def _resolve_groups(table: PositionsTable, rows: list[PositionRow]) -> tuple[list[_GroupInfo], list[str]]:
    first_group: dict[int, int] = {}
    for group, row in enumerate(rows, start=1):
        first_group.setdefault(row.row, group)
    groups: list[_GroupInfo] = []
    notes: list[str] = []
    for group, row in enumerate(rows, start=1):
        solvent = 0
        ref = row.solvent_ref.strip()
        if row.role == "Sample" and ref:
            named = [item for item in table.rows if item.name.casefold() == ref.casefold()]
            labelled = [item for item in table.rows if item.group_label and item.group_label.casefold() == ref.casefold()]
            target = named[0] if named else labelled[0] if labelled else None
            if target is None and ref.isdigit() and 1 <= int(ref) <= len(table.rows):
                target = table.rows[int(ref) - 1]
            label = f"group {group} ({row.name or 'unnamed'})"
            if len(named) > 1:
                notes.append(f"{label}: {len(named)} CSV rows are named {ref!r}, the first is its solvent")
            if target is None:
                notes.append(f"{label}: solvent {ref!r} is not in the CSV, the nearest Solvent is used")
            elif target.row not in first_group:
                notes.append(f"{label}: solvent {ref!r} was not measured in this scan, the nearest Solvent is used")
            else:
                solvent = first_group[target.row]
        groups.append(_GroupInfo(row.name, row.role, solvent))
    return groups, notes


def _find_roles(scan: PlanScan, positions: dict[str, list]) -> tuple[list[_GroupInfo] | None, list[str]]:
    """Names/roles per group from the one positions CSV that matches, sample folder first."""
    checked: list[str] = []
    for folder in (scan.sample_root, scan.experiment_dir):
        try:
            paths = sorted((path for path in folder.glob("*.csv") if path.is_file()), key=lambda p: p.name.lower())
        except OSError:
            paths = []
        matches: list[tuple[Path, list[_GroupInfo], list[str]]] = []
        for path in paths:
            checked.append(path.name)
            try:
                table = read_positions_csv(path)
            except (OSError, ValueError, UnicodeError):
                continue
            rows, _why = match_positions(table, positions)
            if rows is not None:
                groups, notes = _resolve_groups(table, rows)
                matches.append((path, groups, notes))
        if not matches:
            continue
        first_path, first_groups, first_notes = matches[0]
        disagree = [path for path, groups, _notes in matches[1:] if groups != first_groups]
        if disagree:
            names = ", ".join(path.name for path, _groups, _notes in matches)
            return None, [f"positions CSVs disagree on names or roles ({names}): names and roles not filled"]
        others = [path.name for path, _groups, _notes in matches[1:]]
        line = f"names and roles from {first_path}"
        if others:
            line += f" ({', '.join(others)} {'gives' if len(others) == 1 else 'give'} the same)"
        return first_groups, [line, *first_notes]
    where = f"checked {', '.join(checked)}" if checked else "no CSV in the sample or experiment folder"
    return None, [f"no positions CSV matches the logged positions ({where}): names and roles not filled"]


def _apply_roles(groups: list[_GroupInfo]) -> tuple[dict[str, int | None], list[AsaxsPair], list[str]]:
    lines: list[str] = []
    by_role: dict[str, list[int]] = {}
    for number, info in enumerate(groups, start=1):
        by_role.setdefault(info.role, []).append(number)
        if info.role not in {"Sample", "Solvent", "GC", "Air", "Empty"}:
            lines.append(f"group {number} ({info.name or 'unnamed'}) has role {info.role}: not used")
    roles: dict[str, int | None] = {}
    for role in ("GC", "Air", "Empty"):
        found = by_role.get(role, [])
        roles[role] = found[0] if found else None
        if not found:
            lines.append(f"no {role} position in the positions CSV")
        elif len(found) > 1:
            lines.append(f"{len(found)} {role} positions (groups {', '.join(map(str, found))}): group {found[0]} used")
    solvents = by_role.get("Solvent", [])
    samples = by_role.get("Sample", [])
    pairs: list[AsaxsPair] = []
    if samples and not solvents:
        lines.append("no Solvent position in the positions CSV: samples are not paired")
    unpaired: list[str] = []
    for number in samples:
        info = groups[number - 1]
        solvent = info.solvent_group or (min(solvents, key=lambda value: abs(value - number)) if solvents else 0)
        if solvent > 0:
            pairs.append(AsaxsPair(info.name or f"sample_{number}", number, solvent))
        else:
            unpaired.append(f"group {number} {info.name or 'unnamed'}")
    if unpaired:  # an ASAXS task keeps sample names only in its pairs
        lines.append(f"unpaired samples: {', '.join(unpaired)}")
    return roles, pairs, lines


# ------------------------------------------------------------------ the task


def build_plan_task(
    plan: FinishedPlan,
    scan: PlanScan,
    log_entry: Mapping | None,
    log_notes: Iterable[str] = (),
) -> tuple[TaskSpec, list[str]]:
    """The task for one finished plan and its attention lines (status always Needs Attention)."""
    lines: list[str] = []
    entry = dict(log_entry) if log_entry is not None else None
    disk = {detector: disk_scan_files(scan.sample_root, detector, scan.sample_name, scan.scan_number) for detector in DETECTORS}
    received = {detector: [str(path) for path in sort_h5_files(scan.files.get(detector, []))] for detector in DETECTORS}
    present = [detector for detector in DETECTORS if disk[detector] or received[detector]]
    counts = {detector: len(disk[detector]) or len(received[detector]) for detector in DETECTORS}
    count_text = " and ".join(f"{counts[detector]} {detector}" for detector in present) + " files"

    status = str((entry or {}).get("exit_status") or plan.exit_status or "").strip().lower()
    if status and status != "success":
        word = _STATUS_WORDS.get(status)
        lines.append(f"{'plan ' + word if word else 'plan ended with status ' + status}: {count_text}")
    elif not status:
        lines.append(f"plan end status unknown (no stop document, no plan log entry): {count_text}")
    if entry is None:
        lines.append(f"plan log entry not found in {scan.plans_log_path}: groups, frames and positions unknown")
    lines.extend(log_notes)
    lines.extend(scan.notes)

    positions = logged_positions(entry)
    groups: int | None = None
    frames: int | None = None
    if entry is not None:
        lengths = {name: len(values) for name, values in positions.items()}
        if not lengths:
            groups = 1
        elif len(set(lengths.values())) == 1:
            groups = next(iter(lengths.values())) or 1
        else:
            lines.append("logged lists differ in length (" + ", ".join(f"{k} {v}" for k, v in lengths.items()) + ")")
        kwargs = entry.get("kwargs") if isinstance(entry.get("kwargs"), Mapping) else {}
        try:
            frames = int(kwargs.get("num_frame"))
            frames = frames if frames > 0 else None
        except (TypeError, ValueError):
            frames = None
        if frames is None:
            lines.append("num_frame is not in the plan log entry")

    chosen: dict[str, list[str]] = {}
    energies: int | None = None
    per_energy = groups * frames if groups and frames else 0
    if per_energy:
        for detector in present:
            for files in (disk[detector], received[detector]):
                if files and len(files) % per_energy == 0:
                    chosen[detector] = files
                    break
        split = {detector: len(files) // per_energy for detector, files in chosen.items()}
        if len(chosen) != len(present):
            lines.append(
                f"files not filled: {count_text} of scan {scan.scan_number} do not divide into "
                f"{groups} groups x {frames} frames"
            )
            chosen = {}
        elif len(set(split.values())) > 1:
            lines.append(
                "files not filled: the detectors give different energy counts ("
                + ", ".join(f"{detector} {value}" for detector, value in split.items()) + ")"
            )
            chosen = {}
        else:
            energies = next(iter(split.values()), None)
        for detector in chosen:
            if disk[detector] and received[detector] and len(received[detector]) != len(disk[detector]):
                lines.append(
                    f"the online reducer received {len(received[detector])} {detector} files, "
                    f"{len(disk[detector])} are on disk"
                )
            elif chosen[detector] is received[detector] and not disk[detector]:
                lines.append(f"{detector} files taken from the online reducer: not found on disk")
    elif entry is not None and groups and not frames:
        lines.append(f"files not filled: {count_text}, frames per position unknown")
    elif entry is None:
        lines.append(f"files not filled: {count_text}, groups and frames unknown")

    reduction_mode = "saxs" if energies == 1 else "asaxs"
    detector_mode = "both" if len(present) == 2 else present[0].lower() if present else "both"

    role_groups: dict[str, int | None] = {"GC": None, "Air": None, "Empty": None}
    pairs: list[AsaxsPair] = []
    group_names: list[str] = []
    if entry is not None and groups:
        if not positions:
            lines.append("single-spot plan (no logged positions): names and roles not filled")
        else:
            infos, role_lines = _find_roles(scan, positions)
            lines.extend(role_lines)
            if infos is not None:
                group_names = [info.name for info in infos]
                if reduction_mode == "asaxs":
                    role_groups, pairs, apply_lines = _apply_roles(infos)
                    lines.extend(apply_lines)
    if reduction_mode == "saxs":
        pairs = [AsaxsPair(scan.sample_name, 0, 0)]  # the SAXS output name: the plan's sample name

    def setup(detector: str, key: str) -> str:
        return str(plan.setup.get(detector, {}).get(key, "") or "")

    def monitor(detector: str) -> str:
        return setup(detector, "monitor") or default_monitor_key(detector_mode)

    task = TaskSpec(
        task_name=scan.task_name,
        raw_folder=str(scan.sample_root),
        output_dir=str(task_output_dir(scan.sample_root, scan.task_name)),
        num_energies=energies or 1,
        num_groups=groups or 1,
        num_frames=frames or 1,
        pil300k_poni=setup("Pil300K", "poni"),
        pil300k_mask=setup("Pil300K", "mask"),
        eig1m_poni=setup("Eig1M", "poni"),
        eig1m_mask=setup("Eig1M", "mask"),
        pil300k_files=chosen.get("Pil300K", []),
        eig1m_files=chosen.get("Eig1M", []),
        detector_mode=detector_mode,
        reduction_mode=reduction_mode,
        gc_group=role_groups["GC"] if reduction_mode == "asaxs" else None,
        air_group=role_groups["Air"] if reduction_mode == "asaxs" else None,
        empty_group=role_groups["Empty"] if reduction_mode == "asaxs" else None,
        asaxs_pairs=pairs,
        saxs_group_names=group_names if reduction_mode == "saxs" else [],
        pil300k_monitor_key=monitor("Pil300K"),
        eig1m_monitor_key=monitor("Eig1M"),
        pil300k_count=counts["Pil300K"],
        eig1m_count=counts["Eig1M"],
        status="Needs Attention",
    )
    lines = [_clean(line) for line in lines if _clean(line)]
    task.message = "; ".join(lines)
    return task, lines


def attention_message(lines: Sequence[str], preflight_ok: bool, preflight_message: str) -> str:
    """The task's message: the plan's lines, then what the queue's preflight found, then a reminder."""
    merged = [_clean(line) for line in lines if _clean(line)]
    if not preflight_ok:
        for part in str(preflight_message).split(";"):
            part = _clean(part)
            if part and part not in merged:
                merged.append(part)
    merged.append(FINAL_LINE)
    return "; ".join(merged)


# ------------------------------------------------------------------ queue de-duplication


def queued_scan_keys(tasks: Iterable[TaskSpec]) -> set[tuple[str, int | None]]:
    """(raw folder, scan number) of every scan a queued task holds, from its file names or its name."""
    keys: set[tuple[str, int | None]] = set()
    for task in tasks:
        for text in [*task.pil300k_files, *task.eig1m_files]:
            path = Path(text)
            match = SCAN_FILE_RE.match(path.name)
            if match:
                keys.add((_folder_key(_sample_root_of(path)), int(match["scan"])))
        name_match = TASK_SCAN_RE.search(str(task.task_name or ""))
        root = task.sample_root()
        if name_match and root is not None:
            keys.add((_folder_key(root), int(name_match["scan"])))
    return keys


# ------------------------------------------------------------------ collecting a plan's files


@dataclass
class _OpenPlan:
    scan_id: str = ""
    run_uid: str = ""
    files: list[str] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)


class PlanCollector:
    """Files received per detector between a plan's start and stop documents.

    Both detectors' stops of one run (same run uid, else scan id) are joined into one plan.
    """

    def __init__(self) -> None:
        self._open: dict[str, _OpenPlan] = {}
        self._finished: dict[str, dict] = {}

    def start(self, detector: str, scan_id: str = "", run_uid: str = "") -> str | None:
        """New plan for *detector*; a previous one whose stop never came is finished (status unknown)."""
        previous = self._open.pop(detector, None)
        key = self._finish(detector, previous, {}) if previous is not None and previous.files else None
        self._open[detector] = _OpenPlan(str(scan_id or ""), str(run_uid or ""))
        return key

    def add_file(self, detector: str, path: str) -> None:
        record = self._open.setdefault(detector, _OpenPlan())
        text = str(path)
        if text not in record.seen:
            record.seen.add(text)
            record.files.append(text)

    def stop(self, detector: str, scan_id: str = "", info: Mapping | None = None) -> str:
        info = dict(info or {})
        record = self._open.pop(detector, None) or _OpenPlan(str(scan_id or ""), str(info.get("run_uid", "") or ""))
        return self._finish(detector, record, info)

    def _finish(self, detector: str, record: _OpenPlan, info: Mapping) -> str:
        run_uid = record.run_uid or str(info.get("run_uid", "") or "")
        key = run_uid or record.scan_id or "(no scan id)"
        entry = self._finished.setdefault(
            key, {"files": {}, "scan_id": record.scan_id, "run_uid": run_uid, "exit_status": "", "stopped": set()}
        )
        entry["files"][detector] = list(record.files)
        entry["stopped"].add(detector)
        entry["scan_id"] = entry["scan_id"] or record.scan_id
        entry["exit_status"] = str(info.get("exit_status", "") or "") or entry["exit_status"]
        return key

    def complete(self, key: str, detectors: Iterable[str]) -> bool:
        entry = self._finished.get(key)
        return entry is not None and set(detectors) <= entry["stopped"]

    def pending(self) -> list[str]:
        return list(self._finished)

    def pop(self, key: str) -> FinishedPlan | None:
        entry = self._finished.pop(key, None)
        if entry is None:
            return None
        return FinishedPlan(
            files={detector: files for detector, files in entry["files"].items()},
            scan_id=entry["scan_id"],
            run_uid=entry["run_uid"],
            exit_status=entry["exit_status"],
        )
