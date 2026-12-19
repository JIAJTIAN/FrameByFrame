"""Saturated and dead normalization monitors (6.23.0), from the 2026-3 cycle check."""

from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction import monitor_health as mh
from aswaxs_live.reduction.aswaxs_sequence import FrameCurve, ManifestItem, average_groups

RNG = np.random.default_rng(7)
GROUPS = {1: "GC", 2: "Air", 3: "Sample", 6: "Empty"}


def _blocks(levels: dict[int, np.ndarray], noise: float = 0.003, frames: int = 20, ceiling: float | None = None):
    """levels: group -> block level per energy (energy index 1..n)."""
    blocks = {}
    for group, per_energy in levels.items():
        for energy, level in enumerate(per_energy, start=1):
            values = level * (1 + RNG.normal(0, noise, frames))
            if ceiling is not None:
                values = np.minimum(values, ceiling + RNG.integers(0, 8, frames))
            blocks[(energy, group)] = np.round(values)
    return blocks


def _rising(start: float, n: int = 20, total: float = 0.5) -> np.ndarray:
    return start * (1 + total * np.linspace(0, 1, n))


def test_healthy_monitor_passes() -> None:
    blocks = _blocks({1: _rising(36000), 2: _rising(60000), 3: _rising(30000), 6: _rising(48000)})
    health = mh.check_monitor_health(blocks, "WPDS", group_names=GROUPS, air_group=2, gc_group=1)
    assert health.status == mh.STATUS_OK
    assert health.warnings == []
    assert 1.6 < health.air_gc_ratio < 1.7


def test_ceiling_reached_by_air_and_empty_is_saturation() -> None:
    # Ames Mo132 WAXS: WPDS clipped at ~72,730 counts for Air from E2 and Empty from ~E6.
    blocks = _blocks({1: _rising(36000), 2: _rising(72000), 3: _rising(30000), 6: _rising(48000, total=0.6)}, ceiling=72726)
    health = mh.check_monitor_health(blocks, "WPDS", group_names=GROUPS, air_group=2, gc_group=1)
    assert health.status == mh.STATUS_SATURATED
    groups = {group for _, group in health.saturated_blocks}
    assert groups == {2, 6}
    assert min(energy for energy, group in health.saturated_blocks if group == 2) == 2
    assert "Air (group 2) at energies 2-20" in health.warnings[0]
    assert "Empty (group 6)" in health.warnings[0]
    assert abs(health.ceiling - 72730) < 10


def test_one_stable_bright_block_is_not_saturation() -> None:
    # The highest block can be very steady; a ceiling needs blocks of two energies at one value.
    levels = {1: _rising(36000), 2: _rising(60000)}
    levels[2][-1] = 120000
    blocks = _blocks(levels)
    blocks[(20, 2)] = np.full(20, 120000.0)
    health = mh.check_monitor_health(blocks, "WPDS", group_names=GROUPS, air_group=2, gc_group=1)
    assert health.status == mh.STATUS_OK


def test_offset_only_diode_is_dead_not_saturated() -> None:
    # Joseph / Yuxuan: SPDS read ~56-320 counts, the same behind GC as for Air.
    blocks = {key: np.round(315 + RNG.normal(0, 1.5, 20)) for key in ((e, g) for e in range(1, 21) for g in (1, 2, 3))}
    health = mh.check_monitor_health(blocks, "SPDS", group_names=GROUPS, air_group=2, gc_group=1)
    assert health.status == mh.STATUS_DEAD
    assert health.saturated_blocks == []
    assert len(health.warnings) == 1
    assert "does not measure the beam" in health.warnings[0]
    assert abs(health.air_gc_ratio - 1) < 0.01


def test_dead_from_reference_when_no_air_or_gc_role() -> None:
    blocks = {(e, 3): np.round(200 + RNG.normal(0, 1, 10)) for e in range(1, 11)}
    reference = {(e, 3): np.full(10, 30000 * (1 - 0.04 * e)) for e in range(1, 11)}
    health = mh.check_monitor_health(blocks, "SPDS", reference=reference)
    assert health.status == mh.STATUS_DEAD
    assert "reference monitor changes" in health.warnings[0]
    # Without a reference and without roles there is nothing to compare with.
    assert mh.check_monitor_health(blocks, "SPDS").status == mh.STATUS_OK


def test_group_average_keeps_every_frame_monitor(tmp_path: Path) -> None:
    q = np.linspace(0.01, 0.3, 30)
    counts = 1000.0 * np.exp(-5 * q)
    monitors = [3500.0, 3510.0, 1.0, 3490.0]
    curves = [
        FrameCurve(
            item=ManifestItem(index + 1, 4, 2, index + 1, tmp_path / f"f{index}.h5"),
            energy_kev=9.0,
            monitor_value=monitor,
            q=q,
            intensity=counts,
            intensity_error=np.sqrt(counts),
            total_intensity=float(counts.sum()),
            normalized_intensity=counts / monitor,
            normalized_error=np.sqrt(counts) / monitor,
        )
        for index, monitor in enumerate(monitors)
    ]
    average = average_groups(curves, zmax=3.5)[0]
    assert average.frame_monitor_values.tolist() == monitors  # rejected frame included
    assert mh.blocks_from_averages([average])[(4, 2)].tolist() == monitors


def test_warnings_round_trip_through_analysis_file(tmp_path: Path) -> None:
    path = tmp_path / "Eig1M_analysis.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("entry/process_01_reduction")
    blocks = _blocks({1: _rising(36000), 2: _rising(72000)}, ceiling=72726)
    health = mh.check_monitor_health(blocks, "WPDS", group_names=GROUPS, air_group=2, gc_group=1)
    mh.write_monitor_health(path, "entry/process_01_reduction", health)
    assert mh.read_monitor_health_warnings(path) == health.warnings
    with h5py.File(path, "r") as handle:
        group = handle["entry/process_01_reduction/monitor_health"]
        assert group.attrs["status"] == mh.STATUS_SATURATED
        assert set(group["saturated_group_index"][()].tolist()) == {2}
    assert mh.read_monitor_health_warnings(tmp_path / "missing.h5") == []


def test_reduction_run_names_roles_and_prints_warning(capsys) -> None:
    import argparse

    from aswaxs_live.reduction import aswaxs_sequence as seq

    q = np.linspace(0.01, 0.3, 5)
    averages = []
    for (energy, group), values in _blocks({1: _rising(36000), 2: _rising(72000)}, ceiling=72726).items():
        average = seq.GroupAverage(energy, group, q, 9.0, np.ones(5), np.ones(5), 20, 20, 0, [], [], 1.0, float(np.mean(values)))
        average.frame_monitor_values = values
        averages.append(average)
    args = argparse.Namespace(air_group=2, gc_group=1, empty_group=None, sample_group=None)
    health = seq.check_monitor_health_for_run(averages, args, "entry/instrument/NDAttributes/WPDS")
    assert health.status == mh.STATUS_SATURATED
    assert health.monitor_key == "WPDS"
    assert "Air (group 2)" in health.warnings[0]
    assert "WARNING: Monitor WPDS is saturated" in capsys.readouterr().out
    # Averages from older code (no per-frame monitors) are simply not checked.
    for average in averages:
        average.frame_monitor_values = None
    assert seq.check_monitor_health_for_run(averages, args, "WPDS") is None
