"""Dashboard Frame Outliers review: data loader, dialog, saved choices, reducer command."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.reduction import aswaxs_sequence as seq
from aswaxs_live.reduction.energy_trend import STATUS_OK, STATUS_SWITCHED
from aswaxs_live.reduction.frame_qc import write_frame_stability_results
from aswaxs_live.workflows.frame_review import load_frame_review
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec

from test_energy_trend import MONOTONIC, SHAPE, Q, _curves


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _task(tmp_path: Path) -> TaskSpec:
    return TaskSpec(
        task_name="trend",
        raw_folder=str(tmp_path / "raw"),
        output_dir=str(tmp_path / "out"),
        num_energies=len(MONOTONIC),
        num_groups=2,
        num_frames=20,
        pil300k_poni="",
        pil300k_mask="",
        eig1m_poni="",
        eig1m_mask="",
        detector_mode="eig1m",
        gc_group=None,
        air_group=None,
        empty_group=None,
        asaxs_pairs=[AsaxsPair(output_name="Mo132", sample_group=1, solvent_group=2)],
    )


def _write_analysis(tmp_path: Path, monkeypatch, task: TaskSpec, with_trend: bool = True) -> Path:
    curves = _curves(tmp_path, bad_energy=4)
    items = [curve.item for curve in curves]
    averages = seq.average_groups(curves, 3.5)
    if with_trend:
        by_key: dict = {}
        for curve in curves:
            by_key.setdefault((curve.item.energy_index, curve.item.group_index), []).append(curve)
        monkeypatch.setattr(
            seq, "reduce_manifest_frames", lambda group_items, *_a, **_k: by_key[(group_items[0].energy_index, group_items[0].group_index)]
        )
        args = argparse.Namespace(outlier_zmax=3.5, energy_trend_tolerance=0.10, population_choice=[])
        averages, _ = seq.apply_energy_trend_selection(averages, items, args, "WPDS")
    path = task.detector_analysis_h5_path("Eig1M")
    path.parent.mkdir(parents=True, exist_ok=True)
    log = seq._frame_filter_log_from_averages(averages, items, 3.5)
    if not with_trend:  # a file made before the energy-trend check
        log = {key: value for key, value in log.items() if key not in ("frame_total_intensity", "population")}
    process = "/entry/process_01_reduction"
    with h5py.File(path, "w") as handle:
        group = handle.create_group(f"{process}/frame_filter_log")
        for key, value in log.items():
            if value.dtype.kind in "OU":
                group.create_dataset(key, data=value.astype(object), dtype=h5py.string_dtype())
            else:
                group.create_dataset(key, data=value)
        data = handle.create_group(f"{process}/data")
        data["energy"] = [a.energy_kev for a in averages]
        data["energy_index"] = [a.energy_index for a in averages]
        data["group_index"] = [a.group_index for a in averages]
        data["q"] = np.vstack([a.q for a in averages])
        data["I"] = np.vstack([a.avg_intensity for a in averages])
    write_frame_stability_results(path, process, "Eig1M", averages)
    if with_trend:
        seq.write_energy_trend_results(path, process, averages)
    return path


def test_review_lists_the_switched_energy_with_roles(tmp_path: Path, monkeypatch) -> None:
    task = _task(tmp_path)
    path = _write_analysis(tmp_path, monkeypatch, task)
    review = load_frame_review(path, "Eig1M", task)
    assert review.trend_checked
    assert [group.title for group in review.groups] == ["Group 1 · Mo132", "Group 2 · solvent (Mo132)"]
    flagged = review.flagged()
    assert [(g.group_index, e.energy_index, e.status) for g, e in flagged] == [(1, 4, STATUS_SWITCHED)]
    energy = flagged[0][1]
    assert energy.population_sizes == [14, 6]
    assert energy.chosen_population == 1
    assert not energy.accepted[:14].any()
    assert np.all(np.isfinite(energy.total))
    others = [e for g in review.groups for e in g.energies if e is not energy]
    assert {e.status for e in others} == {STATUS_OK}


def test_older_file_gets_a_display_only_trend_check(tmp_path: Path, monkeypatch) -> None:
    task = _task(tmp_path)
    path = _write_analysis(tmp_path, monkeypatch, task, with_trend=False)
    review = load_frame_review(path, "Eig1M", task)
    assert not review.trend_checked
    flagged = review.flagged()
    assert [(g.group_index, e.energy_index, e.status) for g, e in flagged] == [(1, 4, STATUS_SWITCHED)]
    energy = flagged[0][1]
    assert np.all(np.isfinite(energy.total))  # integrated from the stored frame curves
    assert energy.accepted[:14].all()  # nothing was changed in the file: the old filter kept the majority


def test_dialog_saves_a_choice_and_the_queue_passes_it_on(app, tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.frame_outlier_dialog import FrameOutlierDialog
    from aswaxs_live.workflows import queue as queue_module

    task = _task(tmp_path)
    _write_analysis(tmp_path, monkeypatch, task)
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: None)
    dialog = FrameOutlierDialog(task)
    assert dialog.table.rowCount() == 1
    assert len(dialog._panels) == 2
    dialog.table.selectRow(0)
    assert dialog.curve_plot.getPlotItem().listDataItems()  # population curves + neighbour averages
    combo = dialog.table.cellWidget(0, 5)
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels[0] == "Automatic (trend)" and labels[-1].startswith("All frames (plain filter)")
    assert "used now" in labels[2]  # population 2 (the on-trend minority) is in use
    combo.setCurrentIndex(1)  # population 1: the person overrides the trend
    dialog._save()
    assert dialog.saved
    assert task.population_choices == {"Eig1M:1:4": "1"}
    assert task.detector_population_choices("Eig1M") == ["1:4=1"]
    assert task.detector_population_choices("Pil300K") == []

    round_trip = queue_module.task_from_json(queue_module.task_to_json(task))
    assert round_trip.population_choices == {"Eig1M:1:4": "1"}
    monkeypatch.setattr(queue_module, "_detector_batch_source_args", lambda *_a, **_k: [])
    cmd = queue_module._detector_batch_command(task, "Eig1M", "p.poni", "m.msk", tmp_path, 1)
    position = cmd.index("--population-choice")
    assert cmd[position + 1] == "1:4=1"
    parsed = seq.build_parser().parse_args(
        ["--poni", "p", "--mask", "m", "--population-choice", cmd[position + 1]]
    )
    assert seq.parse_population_choices(parsed.population_choice) == {1: {4: 0}}
    dialog.close()


def test_dashboard_review_saves_choices_into_the_queue_file(app, tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.workflows.queue import load_queue

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    window = dashboard.DashboardWindow()
    try:
        assert window.queue_path == tmp_path / "queue.json"
        task = _task(tmp_path)
        window.tasks = [task]
        window.refresh_queue(select_row=0)

        def fake_review(review_task, parent):
            review_task.population_choices = {"Eig1M:1:4": "all"}
            return True

        monkeypatch.setattr(dashboard, "open_frame_outlier_dialog", fake_review)
        window.review_frame_outliers()
        assert load_queue(tmp_path / "queue.json")[0].population_choices == {"Eig1M:1:4": "all"}
        assert window.frame_outliers_action.text() == "Review Frame Outliers…"
    finally:
        window.close()
