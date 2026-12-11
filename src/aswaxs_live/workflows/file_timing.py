"""When raw HDF5 files were written, and where the timing breaks (beam down).

Only directory entries are read; the HDF5 files are never opened.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Sequence

# A gap counts as a pause (not ordinary frame-to-frame time) above this many
# typical intervals, plus a second so 1 ms jitter on fast frames is ignored.
PAUSE_FACTOR = 3.0
PAUSE_MARGIN_S = 1.0
# Pauses that come back again and again (an energy step, a sample change) are
# part of the scan. They count as recurring at this many, and at this share of
# all gaps, so a few beam dumps in a long run are never taken as "normal".
RECURRING_MIN_COUNT = 5
RECURRING_MIN_SHARE = 0.005
# A break is this many times longer than the reference: the typical interval,
# or the 90th percentile of the recurring pauses. Never under a minute.
BREAK_FACTOR = 5.0
BREAK_MIN_S = 60.0


@dataclass(frozen=True)
class TimingBreak:
    row: int  # last file before the gap
    gap_s: float
    reference_s: float  # the interval or pause it was compared with


@dataclass(frozen=True)
class TimingSummary:
    interval_s: float | None  # typical time between consecutive files
    pause_s: float | None  # typical recurring pause, if the scan has one
    breaks: tuple[TimingBreak, ...]


def file_written_times(paths: Sequence[str]) -> list[float | None]:
    """Modification time of each file, None where it cannot be read.

    The creation time is not used: copying a raw folder resets it to the copy
    time, while the modification time is kept and matches the EPICS frame
    timestamp in the file. Each folder is listed once; on Windows the listing
    already carries the times, so 10,000 files cost one directory read.
    """
    by_folder: dict[str, dict[str, float]] = {}
    times: list[float | None] = []
    for path in paths:
        folder = os.path.dirname(path)
        if folder not in by_folder:
            entries: dict[str, float] = {}
            try:
                with os.scandir(folder or ".") as listing:
                    for entry in listing:
                        try:
                            entries[os.path.normcase(entry.name)] = entry.stat().st_mtime
                        except OSError:
                            continue
            except (OSError, ValueError):
                pass
            by_folder[folder] = entries
        times.append(by_folder[folder].get(os.path.normcase(os.path.basename(path))))
    return times


def find_timing_breaks(times: Sequence[float | None]) -> TimingSummary:
    """Gaps between consecutive files that are far longer than the scan's rhythm."""
    gaps = [
        (row, later - earlier)
        for row, (earlier, later) in enumerate(zip(times, times[1:]))
        if earlier is not None and later is not None and later >= earlier
    ]
    if len(gaps) < 2:
        return TimingSummary(None, None, ())
    interval = median(gap for _row, gap in gaps)
    pauses = sorted(gap for _row, gap in gaps if gap > PAUSE_FACTOR * interval + PAUSE_MARGIN_S)
    recurring = len(pauses) >= max(RECURRING_MIN_COUNT, RECURRING_MIN_SHARE * len(gaps))
    pause = pauses[min(len(pauses) - 1, int(0.9 * len(pauses)))] if recurring else None
    reference = pause if pause is not None else interval
    threshold = max(BREAK_FACTOR * reference, BREAK_MIN_S)
    breaks = tuple(TimingBreak(row, gap, reference) for row, gap in gaps if gap > threshold)
    return TimingSummary(interval, pause, breaks)


def format_duration(seconds: float) -> str:
    seconds = abs(seconds)
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def file_name(path: str | Path) -> str:
    return str(path).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
