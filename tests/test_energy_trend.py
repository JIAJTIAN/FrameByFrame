"""Energy-trend frame selection: per group, adjacent energies must follow a smooth trend."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.reduction import aswaxs_sequence as seq
from aswaxs_live.reduction.energy_trend import (
    CHOICE_ALL_FRAMES,
    STATUS_HUMAN,
    STATUS_NOT_CHECKED,
    STATUS_OFF_TREND,
    STATUS_OK,
    STATUS_SWITCHED,
    EnergyFrames,
    reject_outliers,
    select_group_frames,
)

Q = np.linspace(0.01, 0.5, 200)
SHAPE = np.exp(-(Q**2) * 400.0 / 3.0) + 0.02


def _frames(levels: list[float], n_frames: int = 20, bad: dict[int, tuple[int, float]] | None = None, seed: int = 1):
    """One group: energy k has ``n_frames`` frames at level ``levels[k]``; ``bad[k] = (count, factor)``
    makes the first ``count`` frames of energy k ``factor`` times too strong."""
    rng = np.random.default_rng(seed)
    energies = []
    for k, level in enumerate(levels):
        rows = level * SHAPE * (1.0 + 0.002 * rng.standard_normal((n_frames, Q.size)))
        if bad and k in bad:
            count, factor = bad[k]
            rows[:count] *= factor
        totals = np.trapezoid(rows, Q, axis=1)
        energies.append(EnergyFrames.from_curves(k + 1, 1, 9.0 + 0.05 * k, totals, rows))
    return energies


MONOTONIC = [1.00, 0.97, 0.945, 0.925, 0.91, 0.90, 0.893]


def test_smooth_monotonic_group_is_unchanged() -> None:
    energies = _frames(MONOTONIC)
    decisions = select_group_frames(energies, zmax=3.5)
    assert [d.status for d in decisions] == [STATUS_OK] * len(MONOTONIC)
    for energy, decision in zip(energies, decisions):
        assert np.array_equal(decision.keep, reject_outliers(energy.totals, 3.5))


def test_majority_of_bad_frames_is_replaced_by_the_on_trend_minority() -> None:
    energies = _frames(MONOTONIC, bad={3: (14, 1.25)})
    decision = select_group_frames(energies, zmax=3.5)[3]
    assert decision.status == STATUS_SWITCHED
    assert decision.population_sizes == [14, 6]
    assert decision.keep[:14].sum() == 0  # the bad majority is out
    assert decision.keep[14:].sum() >= 5
    # the old filter would have kept the bad majority
    assert reject_outliers(energies[3].totals, 3.5)[:14].all()


def test_bad_majority_at_the_first_energy_is_caught() -> None:
    energies = _frames(MONOTONIC, bad={0: (14, 1.6)})
    decision = select_group_frames(energies, zmax=3.5)[0]
    assert decision.status == STATUS_SWITCHED
    assert decision.keep[:14].sum() == 0


def test_energy_with_every_frame_off_trend_is_flagged_and_kept() -> None:
    energies = _frames(MONOTONIC, bad={4: (20, 1.6)})
    decisions = select_group_frames(energies, zmax=3.5)
    assert decisions[4].status == STATUS_OFF_TREND
    assert np.array_equal(decisions[4].keep, reject_outliers(energies[4].totals, 3.5))
    assert [d.status for k, d in enumerate(decisions) if k != 4] == [STATUS_OK] * 6


def test_real_minimum_and_steep_edge_are_not_outliers() -> None:
    # Air / empty cell pass through a shallow minimum; the sample drops steeply at the edge.
    valley = [1.000, 0.985, 0.975, 0.970, 0.972, 0.980, 0.995]
    edge = [1.00, 0.98, 0.96, 0.94, 0.90, 0.80, 0.68]
    for levels in (valley, edge):
        assert {d.status for d in select_group_frames(_frames(levels), zmax=3.5)} == {STATUS_OK}


def test_two_adjacent_bad_energies_do_not_spoil_each_other() -> None:
    energies = _frames(MONOTONIC + [0.888, 0.885], bad={3: (14, 1.3), 4: (14, 1.3)})
    decisions = select_group_frames(energies, zmax=3.5)
    assert decisions[3].status == STATUS_SWITCHED
    assert decisions[4].status == STATUS_SWITCHED


def test_too_few_energies_or_tolerance_zero_keeps_the_old_filter() -> None:
    few = _frames(MONOTONIC[:3], bad={1: (14, 1.3)})
    off = _frames(MONOTONIC, bad={3: (14, 1.3)})
    for energies, tolerance in ((few, 0.1), (off, 0.0)):
        for energy, decision in zip(energies, select_group_frames(energies, zmax=3.5, tolerance=tolerance)):
            assert decision.status == STATUS_NOT_CHECKED
            assert np.array_equal(decision.keep, reject_outliers(energy.totals, 3.5))


def test_human_choice_overrides_the_trend() -> None:
    energies = _frames(MONOTONIC, bad={3: (14, 1.25)})  # position 3 = energy index 4
    elsewhere = select_group_frames(energies, zmax=3.5, choices={2: 0})
    assert elsewhere[1].status == STATUS_HUMAN and elsewhere[3].status == STATUS_SWITCHED
    majority = select_group_frames(energies, zmax=3.5, choices={4: 0})[3]
    assert majority.status == STATUS_HUMAN and majority.keep[:14].all() and not majority.keep[14:].any()
    minority = select_group_frames(energies, zmax=3.5, choices={4: 1})[3]
    assert minority.status == STATUS_HUMAN and not minority.keep[:14].any()
    every = select_group_frames(energies, zmax=3.5, choices={4: CHOICE_ALL_FRAMES})[3]
    assert every.status == STATUS_HUMAN and every.chosen_population == CHOICE_ALL_FRAMES
    assert np.array_equal(every.keep, reject_outliers(energies[3].totals, 3.5))


def test_population_choice_parsing() -> None:
    assert seq.parse_population_choices(["3:11=2", " 6 : 4 = all "]) == {3: {11: 1}, 6: {4: CHOICE_ALL_FRAMES}}
    with pytest.raises(ValueError):
        seq.parse_population_choices(["3:11=0"])
    with pytest.raises(ValueError):
        seq.parse_population_choices(["3-11=1"])


def _curves(tmp_path: Path, bad_energy: int) -> list[seq.FrameCurve]:
    rng = np.random.default_rng(4)
    curves = []
    sequence = 0
    for energy_index, level in enumerate(MONOTONIC, start=1):
        for group_index, scale in ((1, 1.0), (2, 0.3)):
            for frame_index in range(1, 21):
                sequence += 1
                intensity = scale * level * SHAPE * (1.0 + 0.002 * rng.standard_normal(Q.size))
                if group_index == 1 and energy_index == bad_energy and frame_index <= 14:
                    intensity = intensity * 1.25
                curves.append(
                    seq.FrameCurve(
                        item=seq.ManifestItem(sequence, energy_index, group_index, frame_index, tmp_path / f"f{sequence}.h5"),
                        energy_kev=9.0 + 0.05 * energy_index,
                        monitor_value=1.0,
                        q=Q,
                        intensity=intensity,
                        intensity_error=np.full_like(Q, 1e-3),
                        total_intensity=float(np.trapezoid(intensity, Q)),
                        normalized_intensity=intensity,
                        normalized_error=np.full_like(Q, 1e-3),
                    )
                )
    return curves


def test_sequence_rebuilds_the_majority_bad_group_and_logs_why(tmp_path: Path, monkeypatch) -> None:
    curves = _curves(tmp_path, bad_energy=4)
    items = [curve.item for curve in curves]
    averages = seq.average_groups(curves, 3.5)
    before = {(a.energy_index, a.group_index): a for a in averages}[(4, 1)]
    assert before.kept_count >= 14  # the plain filter keeps the bad majority

    by_key: dict[tuple[int, int], list[seq.FrameCurve]] = {}
    for curve in curves:
        by_key.setdefault((curve.item.energy_index, curve.item.group_index), []).append(curve)
    monkeypatch.setattr(
        seq,
        "reduce_manifest_frames",
        lambda group_items, *_a, **_k: by_key[(group_items[0].energy_index, group_items[0].group_index)],
    )
    args = argparse.Namespace(outlier_zmax=3.5, energy_trend_tolerance=0.10, population_choice=[])
    averages, messages = seq.apply_energy_trend_selection(averages, items, args, "WPDS")
    after = {(a.energy_index, a.group_index): a for a in averages}
    rebuilt = after[(4, 1)]
    assert rebuilt.trend_status == STATUS_SWITCHED
    assert rebuilt.kept_count <= 6
    assert set(rebuilt.rejection_reasons.values()) >= {"energy_trend_off_trend_population"}
    assert np.allclose(rebuilt.avg_intensity, MONOTONIC[3] * SHAPE, rtol=0.01)
    assert all(a.trend_status == STATUS_OK for key, a in after.items() if key != (4, 1))
    assert len(messages) == 1 and "group 1 energy 004" in messages[0]

    log = seq._frame_filter_log_from_averages(averages, items, 3.5)
    rows = (log["energy_index"] == 4) & (log["group_index"] == 1)
    assert list(log["rejection_reason"][rows][:14]) == ["energy_trend_off_trend_population"] * 14
    assert np.all(np.isfinite(log["frame_total_intensity"]))
    assert set(log["population"][rows][:14]) == {0} and set(log["population"][rows][14:]) == {1}

    analysis = tmp_path / "analysis.h5"
    with h5py.File(analysis, "w") as handle:
        handle.create_group("entry/process_01_reduction")
    seq.write_energy_trend_results(analysis, "/entry/process_01_reduction", averages)
    flags = seq.read_energy_trend_flags(analysis)
    assert len(flags) == 1 and flags[0].startswith("group 1 energy 004")
    with h5py.File(analysis, "r") as handle:
        group = handle["entry/process_01_reduction/energy_trend_qc"]
        assert "Ballauff" in group.attrs["basis"]
        assert group["status"].shape == (len(averages),)


def test_reduction_record_holds_trend_settings_only_when_not_default(tmp_path: Path) -> None:
    from aswaxs_live.reduction.stage_markers import reduction_input_record

    poni = tmp_path / "a.poni"
    mask = tmp_path / "a.msk"
    raw = tmp_path / "Eig1M" / "r.h5"
    for path in (poni, mask, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    common = dict(
        raw_files=[raw], dataset_path="d", poni=poni, mask=mask, npt=10, unit="q_A^-1", monitor_key="WPDS",
        num_energies=1, num_groups=1, num_frames=1, outlier_zmax=3.5, delta_energy_percent=1e-3,
    )
    default = reduction_input_record(**common, energy_trend_tolerance=0.10, population_choices=[])
    assert "energy_trend_tolerance" not in default and "population_choices" not in default
    assert default == reduction_input_record(**common)  # files reduced before the check still match
    chosen = reduction_input_record(**common, energy_trend_tolerance=0.0, population_choices=["3:11=all"])
    assert chosen["energy_trend_tolerance"] == 0.0
    assert chosen["population_choices"] == ["3:11=all"]


def test_human_choice_is_logged_even_when_the_frames_do_not_change(tmp_path: Path, monkeypatch) -> None:
    curves = _curves(tmp_path, bad_energy=4)
    items = [curve.item for curve in curves]
    averages = seq.average_groups(curves, 3.5)
    monkeypatch.setattr(seq, "reduce_manifest_frames", lambda *_a, **_k: pytest.fail("nothing to rebuild"))
    args = argparse.Namespace(outlier_zmax=3.5, energy_trend_tolerance=0.10, population_choice=["1:4=all"])
    averages, messages = seq.apply_energy_trend_selection(averages, items, args, "WPDS")
    chosen = {(a.energy_index, a.group_index): a for a in averages}[(4, 1)]
    assert chosen.trend_status == STATUS_HUMAN
    assert messages == [
        "Energy trend: group 1 energy 004 (9.2000 keV): your choice, all frames (plain filter); same frames as before (14 kept)"
    ]


def test_wandering_majority_with_a_few_good_frames_first() -> None:
    # Mo132_Yb 2026-12-12, sample at 8.6994 keV: frames 1-8 steady on the trend, frames 9-20
    # wander 0.8-1.3x with no common level (no coherent bad population).
    energies = _frames(MONOTONIC)
    wander = np.array([1.18, 1.52, 1.75, 1.89, 1.50, 1.48, 1.67, 1.77, 1.70, 1.99, 1.87, 1.70])
    rows = MONOTONIC[3] * SHAPE * (1.0 + 0.002 * np.random.default_rng(7).standard_normal((20, Q.size)))
    rows[8:] *= wander[:, None]
    energies[3] = EnergyFrames.from_curves(4, 1, energies[3].energy_kev, np.trapezoid(rows, Q, axis=1), rows)
    decision = select_group_frames(energies, zmax=3.5)[3]
    assert decision.status == STATUS_SWITCHED
    assert decision.population_sizes[decision.chosen_population] == 8
    assert decision.keep[:8].sum() >= 7 and not decision.keep[8:].any()
    assert reject_outliers(energies[3].totals, 3.5)[8:].sum() >= 6  # the old filter keeps wanderers
