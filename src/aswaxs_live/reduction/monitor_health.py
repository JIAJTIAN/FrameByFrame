"""Is the normalization monitor (beam-stop diode) measuring the beam? Saturated and dead diodes.

Every frame is divided by its monitor reading, so the reading must follow the beam that reached
the detector. Two failures seen in the 2026-3 cycle make that division wrong without any error:

* **Saturated**: the diode (or its amplifier / voltage-to-frequency chain) stops at a ceiling.
  Ames Mo132 WAXS scans: WPDS read 72,726-72,738 counts for Air at every energy from the second
  on, and for the empty capillary from about the sixth; GC and samples stayed below the ceiling.
  Air and Empty divided by a clipped reading come out too high, so transmissions and the empty
  subtraction are wrong at those energies. A real reading changes with energy (flux and diode
  response change by percent between energies), so blocks of *different* energies sitting at one
  identical value can only be a ceiling.
* **Dead**: the diode does not see the beam at all and returns an offset. Joseph's and Yuxuan's
  scans: SPDS read 56-320 counts, the same with GC in the beam as with Air. Any real beam-stop
  monitor reads less behind GC (transmission 0.6-0.95), so Air/GC at the same energy equal to
  within 2 % means the monitor is not measuring the transmitted beam. With the upstream reference
  monitor read (monitor-offset step), a monitor that stays flat while the reference changes by
  more than 10 % is dead too.

Both only warn (with the groups and energies concerned); which frames to trust stays the user's
choice. Results are stored next to the reduction in ``monitor_health``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import h5py
import numpy as np

STATUS_OK = "ok"
STATUS_SATURATED = "saturated"
STATUS_DEAD = "dead"
STATUS_NOT_CHECKED = "not checked"

SATURATION_TOLERANCE = 5e-4  # a reading within this fraction of the run's maximum is "at the ceiling"
SATURATION_GAP = 0.05  # some block must read at least this far below the ceiling (a dead diode reads one level everywhere)
DEAD_RATIO_TOLERANCE = 0.02  # |Air/GC - 1| below this: the monitor does not see GC's absorption
DEAD_FLAT_SPREAD = 0.03  # monitor block medians spread less than this ...
DEAD_REFERENCE_SPREAD = 0.10  # ... while the reference monitor spreads more than this
GROUP_NAME = "monitor_health"

Block = tuple[int, int]  # (energy_index, group_index)


@dataclass
class MonitorHealth:
    monitor_key: str
    status: str = STATUS_NOT_CHECKED
    ceiling: float = float("nan")
    saturated_blocks: list[Block] = field(default_factory=list)  # block median at the ceiling
    frames_at_ceiling: dict[int, int] = field(default_factory=dict)  # group -> frames at the ceiling
    dead_reason: str = ""
    air_gc_ratio: float = float("nan")
    warnings: list[str] = field(default_factory=list)


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array) & (array > 0)]


def _spread(values: np.ndarray) -> float:
    values = _finite(values)
    return float(values.max() / values.min() - 1.0) if values.size >= 2 else 0.0


def _ranges(indices: list[int]) -> str:
    """[2, 3, 4, 7] -> '2-4, 7' (energy indices are 1-based, as in the file names)."""
    indices = sorted(set(indices))
    parts, start = [], None
    for position, value in enumerate(indices):
        if start is None:
            start = value
        if position + 1 == len(indices) or indices[position + 1] != value + 1:
            parts.append(f"{start}" if start == value else f"{start}-{value}")
            start = None
    return ", ".join(parts)


def _name(group: int, names: Mapping[int, str]) -> str:
    return f"{names[group]} (group {group})" if group in names else f"group {group}"


def check_monitor_health(
    blocks: Mapping[Block, np.ndarray],
    monitor_key: str,
    *,
    group_names: Mapping[int, str] | None = None,
    air_group: int | None = None,
    gc_group: int | None = None,
    reference: Mapping[Block, np.ndarray] | None = None,
) -> MonitorHealth:
    """Check the per-frame monitor readings of every (energy, group) block of one run."""
    names = dict(group_names or {})
    health = MonitorHealth(monitor_key)
    medians = {key: float(np.median(values)) for key, values in ((k, _finite(v)) for k, v in blocks.items()) if values.size}
    if not medians:
        return health
    health.status = STATUS_OK
    pooled = np.concatenate([_finite(values) for values in blocks.values()])
    ceiling = float(pooled.max())
    limit = ceiling * (1.0 - SATURATION_TOLERANCE)
    at_ceiling = sorted(key for key, median in medians.items() if median >= limit)
    below = any(median < ceiling * (1.0 - SATURATION_GAP) for median in medians.values())
    if below and len({energy for energy, _ in at_ceiling}) >= 2:
        health.status = STATUS_SATURATED
        health.ceiling = ceiling
        health.saturated_blocks = at_ceiling
        for (energy, group), values in blocks.items():
            count = int(np.count_nonzero(_finite(values) >= limit))
            if count:
                health.frames_at_ceiling[group] = health.frames_at_ceiling.get(group, 0) + count
        by_group: dict[int, list[int]] = {}
        for energy, group in at_ceiling:
            by_group.setdefault(group, []).append(energy)
        where = "; ".join(f"{_name(group, names)} at energies {_ranges(energies)}" for group, energies in sorted(by_group.items()))
        health.warnings.append(
            f"Monitor {monitor_key} is saturated: it reads {ceiling:.0f} counts (one fixed value) for {where}. "
            "Those frames are divided by a clipped reading, so their intensity is too high and transmissions "
            "and Air/Empty subtraction from them are wrong. Lower the diode amplifier gain for the next scan; "
            "treat these groups and energies with care."
        )
    # Dead: only from blocks below the ceiling (two saturated blocks also read the same).
    clear = {key: median for key, median in medians.items() if key not in set(health.saturated_blocks)}
    if air_group is not None and gc_group is not None and air_group != gc_group:
        ratios = [
            clear[(energy, air_group)] / clear[(energy, gc_group)]
            for energy in sorted({energy for energy, _ in clear})
            if (energy, air_group) in clear and (energy, gc_group) in clear
        ]
        if ratios:
            health.air_gc_ratio = float(np.median(ratios))
            if abs(health.air_gc_ratio - 1.0) < DEAD_RATIO_TOLERANCE:
                health.dead_reason = (
                    f"it reads the same with glassy carbon in the beam as with air (Air/GC = {health.air_gc_ratio:.3f}, "
                    f"~{np.median(list(clear.values())):.0f} counts)"
                )
    if not health.dead_reason and reference and len(clear) >= 4:
        reference_medians = [float(np.median(_finite(reference[key]))) for key in clear if key in reference and _finite(reference[key]).size]
        if len(reference_medians) >= 4 and _spread(np.asarray(list(clear.values()))) < DEAD_FLAT_SPREAD and _spread(np.asarray(reference_medians)) > DEAD_REFERENCE_SPREAD:
            health.dead_reason = (
                f"it stays at ~{np.median(list(clear.values())):.0f} counts (within {_spread(np.asarray(list(clear.values()))):.1%}) "
                f"while the reference monitor changes by {_spread(np.asarray(reference_medians)):.0%}"
            )
    if health.dead_reason:
        health.status = STATUS_DEAD
        health.warnings.append(
            f"Monitor {monitor_key} does not measure the beam: {health.dead_reason}. Normalizing by it corrects "
            "neither flux nor transmission. Check the diode and its cable, or reduce with the other beam-stop monitor."
        )
    return health


def blocks_from_averages(averages) -> dict[Block, np.ndarray]:
    """Per-frame monitor readings of each group average (all frames, accepted or not)."""
    return {
        (int(avg.energy_index), int(avg.group_index)): np.asarray(avg.frame_monitor_values, dtype=float)
        for avg in averages
        if getattr(avg, "frame_monitor_values", None) is not None
    }


def reference_blocks(table) -> dict[Block, np.ndarray]:
    """Reference monitor per block from a monitor-offset table (monitor_offset.MonitorTable)."""
    if table is None:
        return {}
    out: dict[Block, list[float]] = {}
    for energy, group, value in zip(table.energy_index, table.group_index, table.reference):
        out.setdefault((int(energy), int(group)), []).append(float(value))
    return {key: np.asarray(values, dtype=float) for key, values in out.items()}


# ---- analysis.h5 ---------------------------------------------------------------------------

def write_monitor_health(analysis_path: Path, process_path: str, health: MonitorHealth) -> None:
    string = h5py.string_dtype()
    with h5py.File(analysis_path, "a") as handle:
        process = handle[process_path]
        if GROUP_NAME in process:
            del process[GROUP_NAME]
        group = process.create_group(GROUP_NAME)
        group.attrs["method"] = (
            "saturated: block medians of two or more energies at one ceiling value (within "
            f"{SATURATION_TOLERANCE:g} of the run maximum); dead: Air/GC monitor ratio within "
            f"{DEAD_RATIO_TOLERANCE:.0%} of 1, or monitor flat (<{DEAD_FLAT_SPREAD:.0%}) while the reference monitor "
            f"changes by more than {DEAD_REFERENCE_SPREAD:.0%}"
        )
        group.attrs["monitor_key"] = health.monitor_key
        group.attrs["status"] = health.status
        group.attrs["ceiling"] = float(health.ceiling)
        group.attrs["air_gc_ratio"] = float(health.air_gc_ratio)
        group.attrs["dead_reason"] = health.dead_reason
        group.create_dataset("warnings", data=np.asarray(health.warnings, dtype=object), dtype=string)
        blocks = np.asarray(health.saturated_blocks, dtype=int).reshape(-1, 2)
        group.create_dataset("saturated_energy_index", data=blocks[:, 0])
        group.create_dataset("saturated_group_index", data=blocks[:, 1])


def read_monitor_health_warnings(analysis_path: Path) -> list[str]:
    """Stored warnings of a detector analysis file (empty when none or not checked)."""
    try:
        with h5py.File(analysis_path, "r") as handle:
            group = handle.get(f"/entry/process_01_reduction/{GROUP_NAME}")
            if group is None or "warnings" not in group:
                return []
            return [value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value) for value in group["warnings"][()]]
    except (OSError, KeyError):
        return []
