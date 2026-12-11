from __future__ import annotations

import os

from aswaxs_live.workflows.file_timing import file_written_times, find_timing_breaks, format_duration


def _energy_scan(steps: int = 100, frames: int = 100) -> list[float]:
    """1 s frames, with a 10-55 s pause at every energy step, like a flow ASAXS scan."""
    times, now = [], 0.0
    for step in range(steps):
        for _frame in range(frames):
            times.append(now)
            now += 1.0
        now += 10.0 + (step * 7) % 46
    return times


def test_regular_samples_with_one_interruption_mark_the_file_before_the_gap() -> None:
    # 30 s per sample; the measurement stops for 45 min after the 31st file.
    times = [30.0 * index for index in range(31)] + [900.0 + 2700.0 + 30.0 * index for index in range(1, 30)]

    summary = find_timing_breaks(times)

    assert summary.interval_s == 30.0
    assert summary.pause_s is None
    assert [(found.row, found.gap_s) for found in summary.breaks] == [(30, 2730.0)]


def test_recurring_energy_step_pauses_are_part_of_the_scan() -> None:
    summary = find_timing_breaks(_energy_scan())

    assert summary.interval_s == 1.0
    assert summary.pause_s is not None and 40.0 < summary.pause_s <= 55.0
    assert summary.breaks == ()


def test_interruption_inside_an_energy_scan_is_found() -> None:
    times = _energy_scan()
    times[4001:] = [value + 20 * 60 for value in times[4001:]]

    breaks = find_timing_breaks(times).breaks

    assert [found.row for found in breaks] == [4000]


def test_a_few_interruptions_are_not_mistaken_for_a_recurring_pause() -> None:
    times = [float(index) for index in range(2000)]
    for row in (300, 800, 1200, 1500, 1700, 1900):
        times[row + 1:] = [value + 900.0 for value in times[row + 1:]]

    assert [found.row for found in find_timing_breaks(times).breaks] == [300, 800, 1200, 1500, 1700, 1900]


def test_short_hiccups_and_missing_times_are_not_interruptions() -> None:
    times: list[float | None] = [float(index) for index in range(200)]
    times[100:] = [value + 20.0 for value in times[100:]]  # 20 s hiccup on 1 s frames
    times[150] = None

    assert find_timing_breaks(times).breaks == ()
    assert find_timing_breaks([]).breaks == ()
    assert find_timing_breaks([5.0]).interval_s is None


def test_file_written_times_reads_modification_times(tmp_path) -> None:
    paths = []
    for index, stamp in enumerate((1_776_233_935.0, 1_776_233_945.0)):
        path = tmp_path / f"S_{index}.h5"
        path.write_bytes(b"")
        os.utime(path, (stamp, stamp))
        paths.append(str(path))

    assert file_written_times(paths + [str(tmp_path / "missing.h5")]) == [1_776_233_935.0, 1_776_233_945.0, None]


def test_format_duration() -> None:
    assert [format_duration(value) for value in (12, 2730, 3 * 3600)] == ["12 s", "46 min", "3.0 h"]
