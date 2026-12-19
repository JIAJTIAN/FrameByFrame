"""Remembered setups: the GC q range of the Task Builder, and where the online reducer's PONI/mask dialogs open."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.workflows import queue
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ---- GC q range ------------------------------------------------------------------------------

def test_gc_q_range_default_is_0p04_to_0p07_and_old_tasks_keep_theirs() -> None:
    from aswaxs_live.reduction import aswaxs_sequence, pipeline

    task = TaskSpec("t", "raw", "out", 3, 5, 10, "", "", "", "", asaxs_pairs=[AsaxsPair("Au", 5, 4)])
    assert task.gc_q_range == (0.04, 0.07)
    assert tuple(aswaxs_sequence.build_parser().parse_args(["--poni", "x", "--mask", "y"]).gc_q_range) == (0.04, 0.07)
    assert pipeline.DEFAULT_GC_Q_RANGE == (0.04, 0.07)
    payload = queue.task_to_json(task)
    del payload["gc_q_min"], payload["gc_q_max"]  # a task saved before 6.21.0 used 0.03-0.20
    assert queue.task_from_json(payload).gc_q_range == (0.03, 0.20)


@pytest.fixture
def dashboard_window(tmp_path, monkeypatch):
    from aswaxs_live.app import dashboard

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    _app()
    windows = []

    def make():
        windows.append(dashboard.DashboardWindow())
        return windows[-1]

    yield make
    for window in windows:
        window.close()


def test_new_task_keeps_the_last_gc_q_range(dashboard_window) -> None:
    window = dashboard_window()
    assert (window.gc_q_min_spin.value(), window.gc_q_max_spin.value()) == (0.04, 0.07)
    window.gc_q_min_spin.setValue(0.05)
    window.gc_q_max_spin.setValue(0.09)
    window.clear_builder()  # File > New Task
    assert (window.gc_q_min_spin.value(), window.gc_q_max_spin.value()) == (0.05, 0.09)
    window.save_builder_settings()
    reopened = dashboard_window()
    assert (reopened.gc_q_min_spin.value(), reopened.gc_q_max_spin.value()) == (0.05, 0.09)


# ---- online reducer: where the PONI / mask dialogs open --------------------------------------

@pytest.fixture
def online(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from aswaxs_live.tools.online_reducer import app as app_module

    _app()
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "online_reducer_settings.json")
    monkeypatch.setattr(app_module, "legacy_settings_file", lambda _name: tmp_path / "none.json")
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    windows = []

    def make():
        windows.append(app_module.MainWindow())
        windows[-1]._suppress_dialogs = True
        return windows[-1]

    yield make
    for window in windows:
        window.deleteLater()
    QtCore.QCoreApplication.processEvents()


def _dialog(monkeypatch, answers: list[str]) -> list[str]:
    """Fake file dialog: records the start folder, answers with the next path."""
    starts: list[str] = []

    def fake(_parent, _title, start, file_filter):
        starts.append(start)
        return (answers.pop(0) if answers else ""), file_filter

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", fake)
    return starts


def _browse(edit: QtWidgets.QLineEdit) -> None:
    edit.parentWidget().findChild(QtWidgets.QPushButton).click()


def _experiment(tmp_path: Path) -> tuple[Path, Path, Path]:
    data = tmp_path / "data"
    experiment = data / "ASWAXS" / "user" / "Exp1"
    raw = experiment / "Sample_A" / "Pil300K" / "Sample_A_0001.h5"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"")
    return data, experiment, raw


def test_dialog_starts_in_the_data_folder(online, tmp_path, monkeypatch) -> None:
    data, experiment, raw = _experiment(tmp_path)
    window = online()
    window.local_path_prefix.setText(str(data))
    window.pil_poni.setText(str(tmp_path / "old_beamtime" / "saxs.poni"))  # a leftover of an earlier beamtime
    (tmp_path / "old_beamtime").mkdir()
    starts = _dialog(monkeypatch, [])
    _browse(window.pil_poni)
    assert starts[-1] == str(data)  # nothing received yet: the data folder on this PC
    window._note_raw_file("Pil300K", str(raw), None)
    _browse(window.pil_poni)
    assert starts[-1] == str(raw.parent.parent)  # the sample folder of the latest raw file
    (experiment / "saxs.poni").write_text("x", encoding="utf-8")
    _browse(window.pil_poni)
    assert starts[-1] == str(experiment)  # the folder above it holds the calibration files


def test_after_the_first_file_the_other_three_open_in_its_folder_and_it_is_remembered(online, tmp_path, monkeypatch) -> None:
    data, experiment, raw = _experiment(tmp_path)
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    window = online()
    window.local_path_prefix.setText(str(data))
    window.eig_mask.setText(str(tmp_path / "elsewhere" / "waxs.npy"))
    starts = _dialog(monkeypatch, [str(calibration / "saxs.poni")])
    _browse(window.pil_poni)
    for edit in (window.pil_mask, window.eig_poni, window.eig_mask):
        _browse(edit)
        assert starts[-1] == str(calibration)
    stored = json.loads((tmp_path / "online_reducer_settings.json").read_text(encoding="utf-8"))
    assert stored["calibration_dir"] == str(calibration)
    assert stored["pil300k_poni"] == ""  # only the folder is remembered; the setup itself still needs Save

    reopened = online()
    reopened.local_path_prefix.setText(str(data))
    starts = _dialog(monkeypatch, [])
    _browse(reopened.eig_poni)
    assert starts[-1] == str(calibration)  # remembered from last time, before the data root
    reopened._note_raw_file("Eig1M", str(raw), None)
    _browse(reopened.eig_poni)
    assert starts[-1] == str(raw.parent.parent)  # a raw file of this beamtime wins over last time's folder


def test_saving_the_setup_keeps_the_remembered_folder(online, tmp_path, monkeypatch) -> None:
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    window = online()
    _dialog(monkeypatch, [str(calibration / "saxs.poni")])
    _browse(window.pil_poni)
    assert window._config_from_ui().calibration_dir == str(calibration)


def test_raw_frame_calibration_question_opens_in_the_same_folder(online, tmp_path, monkeypatch) -> None:
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    window = online()
    _dialog(monkeypatch, [str(calibration / "saxs.poni")])
    _browse(window.pil_poni)
    starts = _dialog(monkeypatch, [])
    window.analysis_workspace._ask_calibration("Pil300K", "no PONI")
    assert starts[-1] == str(calibration)
