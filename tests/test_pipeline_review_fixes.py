"""Fixes from the 6.2.5 review of the SAXS-only and ASAXS pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction import aswaxs_sequence as seq
from aswaxs_live.reduction.stitching import paired_detector_analysis_h5s
from aswaxs_live.reduction.xanos_export import _stack_rows, export_analysis_h5_to_xanos_format
from aswaxs_live.workflows.queue import _pair_name_problems, preflight_task
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec, safe_name


def _task(**kw) -> TaskSpec:
    base = dict(task_name="t", raw_folder="", output_dir="", num_energies=1, num_groups=6, num_frames=1,
                pil300k_poni="", pil300k_mask="", eig1m_poni="", eig1m_mask="")
    base.update(kw)
    return TaskSpec(**base)


def test_stitching_finds_detector_files_of_a_task_name_with_spaces_and_brackets(tmp_path: Path) -> None:
    task_name = "AuNP (5 nm), µ"
    for detector in ("Pil300K", "Eig1M"):
        folder = tmp_path / detector
        folder.mkdir()
        (folder / f"{safe_name(task_name)}_{detector}_analysis.h5").write_bytes(b"")
    found = paired_detector_analysis_h5s(tmp_path / "Pil300K", tmp_path / "Eig1M", sample_names=[safe_name(task_name)])
    assert len(found) == 1
    # What the queue passed before 6.2.5: the raw name matches nothing, so stitching produced no output.
    assert paired_detector_analysis_h5s(tmp_path / "Pil300K", tmp_path / "Eig1M", sample_names=[task_name]) == []


def _avg(group: int, intensity: float, error: float) -> seq.GroupAverage:
    q = np.linspace(0.01, 0.3, 4)
    return seq.GroupAverage(0, group, q, 10.0, np.full(4, intensity), np.full(4, error), 1, 1, 0, [0], [], intensity, 1.0)


def _args(**groups) -> argparse.Namespace:
    base = dict(sample_group=4, air_group=2, empty_group=3, water_group=5, gc_group=None,
                capillary_thickness=0.1, gc_thickness=0.1055)
    base.update(groups)
    return argparse.Namespace(**base)


def test_empty_error_is_not_counted_when_it_cancels() -> None:
    lookup = seq.group_lookup([_avg(2, 1.0, 1.0), _avg(3, 2.0, 1.0), _avg(4, 9.0, 1.0), _avg(5, 4.0, 1.0)])
    record = seq.build_final_record(0, lookup, _args(), None)  # (S-E)-(W-E) = S-W
    np.testing.assert_allclose(record.final_before_fluorescence, 9.0 - 4.0)
    np.testing.assert_allclose(record.final_error, np.sqrt(2.0))
    solid = seq.build_final_record(0, lookup, _args(water_group=3), None)  # solvent = Empty holder
    np.testing.assert_allclose(solid.final_before_fluorescence, 9.0 - 2.0)
    np.testing.assert_allclose(solid.final_error, np.sqrt(2.0))
    no_solvent = seq.build_final_record(0, lookup, _args(water_group=None), None)  # S - E keeps E's error
    np.testing.assert_allclose(no_solvent.final_error, np.sqrt(2.0))


def test_pair_names_that_would_crash_later_are_refused_up_front() -> None:
    pairs = [AsaxsPair("AuNP, 5 nm", 4, 5), AsaxsPair("t=10:30", 4, 5), AsaxsPair("Au NP", 4, 5), AsaxsPair("Au_NP", 6, 5)]
    problems = _pair_name_problems(_task(asaxs_pairs=pairs))
    assert sum("':' or ','" in p for p in problems) == 2
    assert any("same output name 'Au_NP'" in p for p in problems)
    assert _pair_name_problems(_task(asaxs_pairs=[AsaxsPair("film", 4, 2), AsaxsPair("tape", 6, 3)])) == []


def test_saxs_task_with_several_energies_is_stopped_before_running() -> None:
    ok, message = preflight_task(_task(reduction_mode="saxs", num_energies=20, asaxs_pairs=[AsaxsPair("s", 0, 0)]))
    assert not ok and "SAXS only uses 1 energy" in message


def test_saxs_export_keeps_long_curves_and_numbers_files_by_curve(tmp_path: Path) -> None:
    padded = _stack_rows([np.arange(5.0), np.arange(3.0)])
    assert padded.shape == (2, 5) and np.isnan(padded[1, 3:]).all()

    path = tmp_path / "film_analysis.h5"
    with h5py.File(path, "w") as handle:
        curves = handle.create_group("entry/stitched_averages/curves")
        for index, n in ((1, 50), (3, 30)):  # curve 2 failed to stitch; curve 3 is shorter
            group = curves.create_group(f"film_curve_{index:03d}")
            q = np.linspace(0.01, 2.0, n)
            group["q"], group["I"], group["sigma_I"] = q, np.ones(n), np.full(n, 0.1)
    written = export_analysis_h5_to_xanos_format(path, saxs_output_name="film", force_saxs=True)
    names = sorted(p.name for p in written if p.suffix == ".dat")
    assert names == ["film_001_final.dat", "film_003_final.dat"]
    first = (path.parent / "ASWAXS format" / "film" / "film_001_final.dat").read_text().splitlines()
    assert sum(1 for line in first if line and not line.startswith("#")) == 50


def test_group_average_error_is_the_uncertainty_of_the_mean(tmp_path: Path) -> None:
    from aswaxs_live.reduction.aswaxs_sequence import FrameCurve, ManifestItem, average_groups

    q = np.linspace(0.01, 0.3, 8)
    rng = np.random.default_rng(3)
    frames = [1.0 + 0.02 * rng.standard_normal(q.size) for _ in range(10)]
    curves = [
        FrameCurve(
            item=ManifestItem(i, 1, 2, i, tmp_path / f"raw_{i}.h5"), energy_kev=12.0, monitor_value=1.0, q=q,
            intensity=f, intensity_error=np.full_like(q, 0.01), total_intensity=float(np.sum(f)),
            normalized_intensity=f, normalized_error=np.full_like(q, 0.01),
        )
        for i, f in enumerate(frames, start=1)
    ]
    average = average_groups(curves, zmax=50.0)[0]
    stack = np.vstack(frames)
    np.testing.assert_allclose(average.avg_error, stack.std(axis=0, ddof=1) / np.sqrt(10))
