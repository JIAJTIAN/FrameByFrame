"""Fixed offsets in the beam monitors, measured from frames where the beam changed.

Frames are normalized as ``I / W`` (W = WPDS for Eig1M, SPDS for Pil300K). If W carries
``b0`` counts that are not beam, ``I / W`` is too low by ``(W - b0) / W``; the error grows where
W is small (absorbing samples, low energy), so in an energy scan it fakes an I-vs-energy trend.

Within one (energy, group) block the sample, position and energy are fixed, so W should be
proportional to a reference monitor M (default MonitorS). A beam drop inside the block spreads M;
the block's line ``W = a*M + b`` then misses the origin by ``b = b0 - a*c``, where ``c`` is the
reference monitor's own offset. ``b`` against ``a`` over blocks with different transmissions
(air vs. sample) gives both offsets.

The table is read from the raw files' metadata before the reduction (cheap), so the reduction
normalizes every frame once with the chosen ``b0`` (``I / (W - b0)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import h5py
import numpy as np

MODE_OFF = "off"
MODE_AUTO = "auto"
MODE_MANUAL = "manual"
MODES = (MODE_AUTO, MODE_MANUAL, MODE_OFF)
DEFAULT_REFERENCE_KEY = "MonitorS"
DEFAULT_MIN_FRAMES = 8
DEFAULT_MIN_RATIO = 1.3

MIN_BLOCK_R = 0.99  # a block enters the global fit only if its line is this straight
MIN_BLOCKS_DETERMINABLE = 3
MIN_SLOPE_SPREAD = 0.05  # std(a)/mean(a): air vs. sample positions give the spread
MIN_BLOCKS_APPLY = 5
MIN_SIGNIFICANCE = 3.0  # b0 / sigma(b0)
MAX_RMS_FRACTION = 0.25  # rms residual of b = b0 - a*c, relative to b0
MAX_MONITOR_FRACTION = 0.5  # b0 must stay below half the smallest group-median monitor
FLOOR_FRACTION = 0.1  # monitor - b0 must exceed max(1, 0.1*b0), else the frame is rejected
WARN_FRACTION = 0.01  # warn when b0 exceeds 1 % of a sample/solvent/GC group's monitor

STATUS_STABLE = "not measurable - beam was stable"
STATUS_UNDETERMINED = "not determinable"
STATUS_FITTED = "fitted"
REJECT_REASON = "monitor_at_offset"


def offset_floor(b0: float) -> float:
    """Smallest corrected monitor a frame may have; at or below it the frame is rejected."""
    return max(1.0, FLOOR_FRACTION * float(b0)) if b0 else 0.0


def corrected_monitor_ok(monitor: float, b0: float) -> bool:
    if not b0:
        return True
    return bool(np.isfinite(monitor) and float(monitor) - float(b0) > offset_floor(b0))


# ---- table ---------------------------------------------------------------------------------

@dataclass
class MonitorTable:
    """One row per frame (manifest order)."""

    path: list[str]
    sequence_index: np.ndarray
    energy_index: np.ndarray
    group_index: np.ndarray
    monitor: np.ndarray
    reference: np.ndarray
    setting: list[str]  # gain setting label, e.g. "WPDS 5/2, MonitorS 2/2"

    def __len__(self) -> int:
        return len(self.path)


def _scalar(handle: h5py.File, key: str) -> float:
    for candidate in ([key] if "/" in key else []) + [f"entry/instrument/NDAttributes/{key}"]:
        if candidate in handle:
            value = np.asarray(handle[candidate][()])
            return float(value.reshape(-1)[0]) if value.size else float("nan")
    return float("nan")


def _gain_text(value: float) -> str:
    return "?" if not np.isfinite(value) else f"{value:g}"


def _read_values(paths: Sequence[str], monitor_key: str, reference_key: str) -> list[tuple[float, float, str]]:
    values = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            monitor = _scalar(handle, monitor_key)
            reference = _scalar(handle, reference_key)
            gains = [_scalar(handle, f"{key}_Sens{suffix}") for key in (monitor_key, reference_key) for suffix in ("", "_Unit")]
        setting = f"{monitor_key} {_gain_text(gains[0])}/{_gain_text(gains[1])}, {reference_key} {_gain_text(gains[2])}/{_gain_text(gains[3])}"
        values.append((monitor, reference, setting))
    return values


PARALLEL_READ_MIN_FILES = 400


def read_monitor_table(
    items: Sequence[object], monitor_key: str, reference_key: str = DEFAULT_REFERENCE_KEY, jobs: int = 1
) -> MonitorTable:
    """Read the monitor, the reference monitor and their gains of every manifest item (read-only).

    Network folders make each file open slow (~20 ms); with ``jobs`` > 1 the files are read in
    that many processes (the reduction's workers are not started yet).
    """
    paths = [str(item.path) for item in items]
    jobs = max(1, min(int(jobs or 1), len(paths) // 100 or 1))
    if jobs > 1 and len(paths) >= PARALLEL_READ_MIN_FILES:
        import concurrent.futures  # pylint: disable=import-outside-toplevel

        size = -(-len(paths) // (jobs * 4))
        chunks = [paths[start : start + size] for start in range(0, len(paths), size)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as executor:
            parts = list(executor.map(_read_values, chunks, [monitor_key] * len(chunks), [reference_key] * len(chunks)))
        values = [value for part in parts for value in part]
    else:
        values = _read_values(paths, monitor_key, reference_key)
    rows = [
        (path, item.sequence_index, item.energy_index, item.group_index, monitor, reference, setting)
        for path, item, (monitor, reference, setting) in zip(paths, items, values)
    ]
    return MonitorTable(
        path=[row[0] for row in rows],
        sequence_index=np.asarray([row[1] for row in rows], dtype=int),
        energy_index=np.asarray([row[2] for row in rows], dtype=int),
        group_index=np.asarray([row[3] for row in rows], dtype=int),
        monitor=np.asarray([row[4] for row in rows], dtype=float),
        reference=np.asarray([row[5] for row in rows], dtype=float),
        setting=[row[6] for row in rows],
    )


# ---- fits ------------------------------------------------------------------------------------

@dataclass
class BlockFit:
    setting: str
    energy_index: int
    group_index: int
    a: float
    b: float
    r: float
    n: int
    used: bool  # straight enough to enter the global fit
    rows: np.ndarray  # table rows of this block's frames


@dataclass
class SettingFit:
    setting: str
    status: str
    blocks: list[BlockFit]
    b0: float = float("nan")
    b0_sigma: float = float("nan")
    c: float = float("nan")
    c_sigma: float = float("nan")
    rms: float = float("nan")
    passes: bool = False
    reason: str = ""  # why a fitted b0 is not applied in auto mode
    frame_count: int = 0

    @property
    def used_blocks(self) -> list[BlockFit]:
        return [block for block in self.blocks if block.used]


@dataclass
class MonitorOffsetResult:
    """The fit of every gain setting and the b0 the reduction applies."""

    mode: str
    monitor_key: str
    reference_key: str
    min_frames: int
    min_ratio: float
    settings: list[SettingFit]
    source: str = "none"  # "fit", "manual" or "none"
    manual_value: float = 0.0
    applied: dict[str, float] = field(default_factory=dict)  # gain setting -> b0 applied
    table: MonitorTable | None = None
    warnings: list[str] = field(default_factory=list)

    def offset_for_setting(self, setting: str) -> float:
        return float(self.applied.get(setting, 0.0))

    def offset_map(self) -> dict[str, float]:
        """Raw file path -> b0 for every frame that is corrected (others are not listed)."""
        if self.table is None:
            return {}
        return {
            path: self.applied[setting]
            for path, setting in zip(self.table.path, self.table.setting)
            if self.applied.get(setting)
        }

    def summary(self) -> str:
        parts = []
        for fit in self.settings:
            text = f"{fit.setting}: {fit.status}"
            if fit.status == STATUS_FITTED:
                text += (
                    f", b0 = {fit.b0:.1f} +- {fit.b0_sigma:.1f}, c = {fit.c:.1f} +- {fit.c_sigma:.1f} counts, "
                    f"rms {fit.rms:.1f} from {len(fit.used_blocks)} blocks"
                )
                if not fit.passes:
                    text += f" (not applied: {fit.reason})"
            parts.append(text)
        applied = ", ".join(f"{setting}: {value:.1f}" for setting, value in self.applied.items() if value)
        head = f"Monitor offset ({self.mode}): " + ("b0 applied " + applied if applied else "no correction")
        return head + ("; " + "; ".join(parts) if parts else "")


def _line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")
    return float(slope), float(intercept), r


def fit_blocks(table: MonitorTable, setting: str, min_frames: int, min_ratio: float) -> list[BlockFit]:
    blocks: list[BlockFit] = []
    in_setting = np.asarray([value == setting for value in table.setting], dtype=bool)
    keys = sorted({(int(e), int(g)) for e, g, ok in zip(table.energy_index, table.group_index, in_setting) if ok})
    for energy, group in keys:
        rows = np.flatnonzero(in_setting & (table.energy_index == energy) & (table.group_index == group))
        monitor, reference = table.monitor[rows], table.reference[rows]
        good = np.isfinite(monitor) & np.isfinite(reference) & (reference > 0) & (monitor > 0)
        rows, monitor, reference = rows[good], monitor[good], reference[good]
        if rows.size < max(3, int(min_frames)) or reference.max() / reference.min() < float(min_ratio):
            continue
        a, b, r = _line(reference, monitor)
        blocks.append(BlockFit(setting, energy, group, a, b, r, int(rows.size), bool(np.isfinite(r) and r >= MIN_BLOCK_R), rows))
    return blocks


def fit_setting(table: MonitorTable, setting: str, min_frames: int = DEFAULT_MIN_FRAMES, min_ratio: float = DEFAULT_MIN_RATIO) -> SettingFit:
    blocks = fit_blocks(table, setting, min_frames, min_ratio)
    frame_count = sum(1 for value in table.setting if value == setting)
    if not blocks:
        return SettingFit(setting, STATUS_STABLE, blocks, frame_count=frame_count)
    used = [block for block in blocks if block.used]
    slopes = np.asarray([block.a for block in used], dtype=float)
    if len(used) < MIN_BLOCKS_DETERMINABLE or np.mean(slopes) <= 0 or np.std(slopes) / np.mean(slopes) < MIN_SLOPE_SPREAD:
        return SettingFit(setting, STATUS_UNDETERMINED, blocks, frame_count=frame_count)
    intercepts = np.asarray([block.b for block in used], dtype=float)
    slope, b0 = np.polyfit(slopes, intercepts, 1)
    residual = intercepts - (b0 + slope * slopes)
    n = len(used)
    dof = max(1, n - 2)
    s2 = float(np.sum(residual**2) / dof)
    sxx = float(np.sum((slopes - slopes.mean()) ** 2))
    fit = SettingFit(
        setting,
        STATUS_FITTED,
        blocks,
        b0=float(b0),
        b0_sigma=float(np.sqrt(s2 * (1.0 / n + slopes.mean() ** 2 / sxx))),
        c=float(-slope),
        c_sigma=float(np.sqrt(s2 / sxx)),
        rms=float(np.sqrt(np.mean(residual**2))),
        frame_count=frame_count,
    )
    fit.passes, fit.reason = _check(fit, table)
    return fit


def _group_medians(table: MonitorTable, setting: str | None = None) -> dict[int, float]:
    medians: dict[int, float] = {}
    for group in sorted(set(int(value) for value in table.group_index)):
        rows = table.group_index == group
        if setting is not None:
            rows &= np.asarray([value == setting for value in table.setting], dtype=bool)
        values = table.monitor[rows]
        values = values[np.isfinite(values) & (values > 0)]
        if values.size:
            medians[group] = float(np.median(values))
    return medians


def _check(fit: SettingFit, table: MonitorTable) -> tuple[bool, str]:
    if len(fit.used_blocks) < MIN_BLOCKS_APPLY:
        return False, f"only {len(fit.used_blocks)} blocks (needs {MIN_BLOCKS_APPLY})"
    if not fit.b0 > 0:
        return False, f"b0 = {fit.b0:.1f} is not positive"
    if fit.b0 < MIN_SIGNIFICANCE * fit.b0_sigma:
        return False, f"b0 = {fit.b0:.1f} +- {fit.b0_sigma:.1f} is not significant"
    if fit.rms > MAX_RMS_FRACTION * fit.b0:
        return False, f"blocks scatter by {fit.rms:.1f} counts about b = b0 - a*c (over {MAX_RMS_FRACTION:.0%} of b0)"
    medians = _group_medians(table, fit.setting)
    if medians and fit.b0 >= MAX_MONITOR_FRACTION * min(medians.values()):
        return False, f"b0 is over half of the smallest group monitor ({min(medians.values()):.0f})"
    return True, ""


def measure_monitor_offset(
    table: MonitorTable,
    *,
    mode: str = MODE_AUTO,
    monitor_key: str = "WPDS",
    reference_key: str = DEFAULT_REFERENCE_KEY,
    manual_value: float = 0.0,
    min_frames: int = DEFAULT_MIN_FRAMES,
    min_ratio: float = DEFAULT_MIN_RATIO,
    report_groups: Mapping[int, str] | None = None,
) -> MonitorOffsetResult:
    """Fit every gain setting and choose the b0 to apply for *mode* (auto / manual / off)."""
    if mode not in MODES:
        raise ValueError(f"Unknown monitor offset mode {mode!r}; use one of {', '.join(MODES)}")
    settings = list(dict.fromkeys(table.setting))
    fits = [fit_setting(table, setting, min_frames, min_ratio) for setting in settings]
    result = MonitorOffsetResult(mode, monitor_key, reference_key, int(min_frames), float(min_ratio), fits, table=table)
    if mode == MODE_MANUAL and manual_value:
        result.source = "manual"
        result.manual_value = float(manual_value)
        result.applied = {setting: float(manual_value) for setting in settings}
    elif mode == MODE_AUTO:
        result.applied = {fit.setting: fit.b0 for fit in fits if fit.status == STATUS_FITTED and fit.passes}
        result.source = "fit" if result.applied else "none"
    result.warnings = offset_warnings(result, report_groups or {})
    return result


def offset_warnings(result: MonitorOffsetResult, report_groups: Mapping[int, str]) -> list[str]:
    """Warn when b0 is over 1 % of a sample, solvent or GC group's monitor (applied or not)."""
    table = result.table
    if table is None or not report_groups:
        return []
    lines: list[str] = []
    for fit in result.settings:
        applied = result.applied.get(fit.setting, 0.0)
        b0 = applied or (fit.b0 if fit.status == STATUS_FITTED and fit.b0 > 0 else 0.0)
        if not b0:
            continue
        medians = {group: value for group, value in _group_medians(table, fit.setting).items() if group in report_groups}
        fractions = {group: b0 / value for group, value in medians.items() if value > 0}
        if not fractions or max(fractions.values()) <= WARN_FRACTION:
            continue
        low, high = min(fractions.values()), max(fractions.values())
        span = f"{low:.0%}" if abs(high - low) < 0.005 else f"{low:.0%}-{high:.0%}"
        where = f" ({fit.setting})" if len(result.settings) > 1 else ""
        trends = _fake_trends(table, fit.setting, b0, report_groups)
        trend_text = "; implied fake trend first-to-last energy: " + ", ".join(trends) if trends else ""
        if applied:
            how = "manual value" if result.source == "manual" else "this run's fit"
            lines.append(
                f"Monitor {result.monitor_key}{where} reads ~{b0:.0f} counts that are not beam ({span} of the sample, "
                f"solvent and GC readings); corrected with b0 from {how}{trend_text}."
            )
        else:
            lines.append(
                f"Monitor {result.monitor_key}{where} reads ~{b0:.0f} counts that are not beam ({span} of the sample, "
                f"solvent and GC readings); this can fake an I-vs-energy trend{trend_text}. Not corrected"
                f"{': ' + fit.reason if fit.reason and result.mode == MODE_AUTO else ''}. Maybe check the monitor offset."
            )
    return lines


def _fake_trends(table: MonitorTable, setting: str, b0: float, report_groups: Mapping[int, str]) -> list[str]:
    in_setting = np.asarray([value == setting for value in table.setting], dtype=bool)
    energies = sorted(set(int(value) for value in table.energy_index[in_setting]))
    if len(energies) < 2:
        return []
    texts = []
    for group, name in sorted(report_groups.items()):
        values = []
        for energy in (energies[0], energies[-1]):
            rows = in_setting & (table.group_index == group) & (table.energy_index == energy)
            monitor = table.monitor[rows]
            monitor = monitor[np.isfinite(monitor) & (monitor > 0)]
            values.append(float(np.median(monitor)) if monitor.size else float("nan"))
        if all(np.isfinite(values)):
            texts.append(f"{name} {b0 / values[0] - b0 / values[1]:+.2%}")
    return texts


# ---- analysis.h5 ---------------------------------------------------------------------------

GROUP_NAME = "monitor_linearity"


def write_monitor_linearity(analysis_path: Path, process_path: str, result: MonitorOffsetResult) -> None:
    string = h5py.string_dtype()
    with h5py.File(analysis_path, "a") as handle:
        process = handle[process_path]
        if GROUP_NAME in process:
            del process[GROUP_NAME]
        group = process.create_group(GROUP_NAME)
        group.attrs["method"] = (
            "Per (energy, group) block with a beam change: monitor = a*reference + b; across blocks "
            "b = b0 - a*c (b0: normalization-monitor offset, c: reference-monitor offset). "
            "Normalization uses monitor - b0 when applied."
        )
        for key, value in (
            ("mode", result.mode),
            ("source", result.source),
            ("monitor_key", result.monitor_key),
            ("reference_key", result.reference_key),
            ("manual_value", float(result.manual_value)),
            ("min_frames", int(result.min_frames)),
            ("min_ratio", float(result.min_ratio)),
            ("summary", result.summary()),
        ):
            group.attrs[key] = value
        group.create_dataset("warnings", data=np.asarray(result.warnings, dtype=object), dtype=string)
        fits = result.settings
        group.create_dataset("setting", data=np.asarray([fit.setting for fit in fits], dtype=object), dtype=string)
        group.create_dataset("status", data=np.asarray([fit.status for fit in fits], dtype=object), dtype=string)
        group.create_dataset("reason", data=np.asarray([fit.reason for fit in fits], dtype=object), dtype=string)
        for name in ("b0", "b0_sigma", "c", "c_sigma", "rms"):
            group.create_dataset(name, data=np.asarray([getattr(fit, name) for fit in fits], dtype=float))
        group.create_dataset("passes", data=np.asarray([fit.passes for fit in fits], dtype=bool))
        group.create_dataset("b0_applied", data=np.asarray([result.applied.get(fit.setting, 0.0) for fit in fits], dtype=float))
        group.create_dataset("frame_count", data=np.asarray([fit.frame_count for fit in fits], dtype=int))
        blocks = [(index, block) for index, fit in enumerate(fits) for block in fit.blocks]
        block_group = group.create_group("blocks")
        block_group.create_dataset("setting_index", data=np.asarray([index for index, _ in blocks], dtype=int))
        for name, dtype in (("energy_index", int), ("group_index", int), ("a", float), ("b", float), ("r", float), ("n", int), ("used", bool)):
            block_group.create_dataset(name, data=np.asarray([getattr(block, name) for _, block in blocks], dtype=dtype))
        table = result.table
        points = block_group.create_group("frames")
        rows = [(row_index, row) for row_index, (_, block) in enumerate(blocks) for row in block.rows]
        points.create_dataset("block", data=np.asarray([row_index for row_index, _ in rows], dtype=int))
        points.create_dataset("monitor", data=np.asarray([table.monitor[row] for _, row in rows], dtype=float) if table else np.empty(0))
        points.create_dataset("reference", data=np.asarray([table.reference[row] for _, row in rows], dtype=float) if table else np.empty(0))


@dataclass
class StoredMonitorLinearity:
    mode: str
    source: str
    monitor_key: str
    reference_key: str
    summary: str
    warnings: list[str]
    settings: list[dict]
    blocks: dict[str, np.ndarray]
    frames: dict[str, np.ndarray]


def _texts(values: Iterable) -> list[str]:
    return [value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value) for value in values]


def read_monitor_linearity(analysis_path: Path) -> StoredMonitorLinearity | None:
    """The stored monitor-offset record of a detector analysis file, or None."""
    try:
        with h5py.File(analysis_path, "r") as handle:
            group = handle.get(f"/entry/process_01_reduction/{GROUP_NAME}")
            if group is None:
                return None
            attrs = {key: (value.decode() if isinstance(value, bytes) else value) for key, value in group.attrs.items()}
            settings = []
            names = _texts(group["setting"][()])
            for row, name in enumerate(names):
                settings.append(
                    {
                        "setting": name,
                        "status": _texts(group["status"][()])[row],
                        "reason": _texts(group["reason"][()])[row],
                        **{key: float(group[key][row]) for key in ("b0", "b0_sigma", "c", "c_sigma", "rms", "b0_applied")},
                        "passes": bool(group["passes"][row]),
                        "frame_count": int(group["frame_count"][row]),
                    }
                )
            blocks = {key: np.asarray(group["blocks"][key][()]) for key in group["blocks"] if key != "frames"}
            frames = {key: np.asarray(group["blocks/frames"][key][()]) for key in group["blocks/frames"]}
            return StoredMonitorLinearity(
                mode=str(attrs.get("mode", "")),
                source=str(attrs.get("source", "")),
                monitor_key=str(attrs.get("monitor_key", "")),
                reference_key=str(attrs.get("reference_key", "")),
                summary=str(attrs.get("summary", "")),
                warnings=_texts(group["warnings"][()]),
                settings=settings,
                blocks=blocks,
                frames=frames,
            )
    except (OSError, KeyError):
        return None


def record_settings(mode: str, reference_key: str, manual_value: float, min_frames: int, min_ratio: float) -> dict | None:
    """The reduction input record's ``monitor_offset`` entry; None when off (old files still match)."""
    mode = str(mode or MODE_OFF)
    if mode == MODE_OFF:
        return None
    record: dict[str, object] = {
        "mode": mode,
        "reference_key": str(reference_key or DEFAULT_REFERENCE_KEY),
        "min_frames": int(min_frames),
        "min_ratio": float(min_ratio),
    }
    if mode == MODE_MANUAL:
        record["manual_value"] = float(manual_value or 0.0)
    return record
