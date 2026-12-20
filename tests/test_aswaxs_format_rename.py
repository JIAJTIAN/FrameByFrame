"""The exported .dat folder is "ASWAXS format" (6.27.0); 6.25-era "XAnos format" results still open."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np

from aswaxs_live.reduction.xanos_export import (
    ASWAXS_FILE_LIST_NAME,
    ASWAXS_FOLDER_NAME,
    LEGACY_FOLDER_NAMES,
    export_analysis_h5_to_xanos_format,
)
from aswaxs_live.workflows.queue import (
    _saxs_dat_names_changed,
    _xanos_dat_missing,
    task_format_dat_files,
)
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec

Q = np.linspace(0.01, 0.1, 5)


def _asaxs_h5(path: Path) -> Path:
    with h5py.File(path, "w") as handle:
        data = handle.create_group("/entry/asaxs_outputs/Au/corrected_I_q_E")
        data["q"] = Q
        data["I"] = np.asarray([[1.0, 2, 3, 4, 5], [2.0, 3, 4, 5, 6]])
        data["sigma_I"] = np.full((2, 5), 0.1)
        data["energy"] = np.asarray([11.9, 11.92])
        data["xanos_calibration_factor"] = np.asarray([2.0, 2.0])
        data["sample_thickness"] = np.asarray([0.15, 0.15])
    return path


def _task(tmp_path: Path, asaxs: bool = True) -> TaskSpec:
    return TaskSpec(
        task_name="Au_task",
        raw_folder=str(tmp_path / "raw"),
        output_dir=str(tmp_path),
        num_energies=2,
        num_groups=1,
        num_frames=1,
        pil300k_poni="",
        pil300k_mask="",
        eig1m_poni="",
        eig1m_mask="",
        reduction_mode="asaxs" if asaxs else "saxs",
        asaxs_pairs=[AsaxsPair("Au", 1, 1)] if asaxs else [],
    )


def _legacy_files(tmp_path: Path, name: str, files: list[str]) -> Path:
    folder = tmp_path / "XAnos format" / name
    folder.mkdir(parents=True)
    for file in files:
        (folder / file).write_text("# Energy=11.9\n0.01 1 0.1\n", encoding="utf-8")
    return folder


def test_names() -> None:
    assert ASWAXS_FOLDER_NAME == "ASWAXS format"
    assert ASWAXS_FILE_LIST_NAME == "aswaxs_file_list.txt"
    assert "XAnos format" in LEGACY_FOLDER_NAMES


def test_pipeline_export_writes_the_aswaxs_format_folder(tmp_path: Path) -> None:
    written = export_analysis_h5_to_xanos_format(_asaxs_h5(tmp_path / "Au_task_analysis.h5"))
    folder = tmp_path / "ASWAXS format" / "Au"
    assert sorted(path.name for path in written) == [
        "aswaxs_file_list.txt", "energy_001_Au_final.dat", "energy_002_Au_final.dat"]
    assert all(path.parent == folder for path in written)
    assert not (tmp_path / "XAnos format").exists()
    header = (folder / "energy_001_Au_final.dat").read_text(encoding="utf-8")
    assert "ASWAXS format reduced I-q curve (XAnoS-readable)" in header
    # The keys XAnoS parses are unchanged.
    for key in ("#Energy=11.9", "#CF=2", "#Thickness=0.15", "#xrf_bkg=0", "#metadata_json=", "#col_names=", "#columns="):
        assert key in header


def test_send_to_xanos_finds_old_and_new_folders(tmp_path: Path) -> None:
    task = _task(tmp_path)
    old = _legacy_files(tmp_path, "Au", ["energy_001_Au_final.dat", "energy_002_Au_final.dat"])
    assert task_format_dat_files(task) == [old / "energy_001_Au_final.dat", old / "energy_002_Au_final.dat"]
    export_analysis_h5_to_xanos_format(_asaxs_h5(tmp_path / "Au_task_analysis.h5"))
    new = tmp_path / "ASWAXS format" / "Au"
    # Both present (a task redone in 6.27): the new folder wins, the old files are not mixed in.
    assert task_format_dat_files(task) == [new / "energy_001_Au_final.dat", new / "energy_002_Au_final.dat"]


def test_old_results_count_as_present_for_continue(tmp_path: Path) -> None:
    task = _task(tmp_path)
    assert _xanos_dat_missing(task)
    _legacy_files(tmp_path, "Au", ["energy_001_Au_final.dat"])
    assert not _xanos_dat_missing(task)  # a 6.25 result is not re-exported by Continue


def test_saxs_group_renames_are_seen_in_the_old_folder(tmp_path: Path) -> None:
    task = _task(tmp_path, asaxs=False)
    task.asaxs_pairs = [AsaxsPair("AuNP", 1, 1)]  # SAXS only: the first row names the output
    task.saxs_group_names = ["water"]
    _legacy_files(tmp_path, "AuNP", ["AuNP_001_old_final.dat"])
    assert _saxs_dat_names_changed(task)


def test_dashboard_text_says_aswaxs_format(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    labels = [window.reduction_mode_combo.itemText(row) for row in range(window.reduction_mode_combo.count())]
    assert labels == ["ASAXS / ASWAXS format", "SAXS only"]
    assert "XAnoS" not in window.saxs_name_edit.toolTip()
    assert "ASWAXS-format" in window.saxs_name_edit.toolTip()
    assert "processed by XAnoS" not in dashboard._ASAXS_SVG
    # The external program keeps its name.
    assert window.send_to_xanos_action.text() == "Send to XAnoS Components"
