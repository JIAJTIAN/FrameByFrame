"""One window for the Online 1-D Reducer and the I-q Viewer (6.22.0)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from aswaxs_live.app import dashboard
from aswaxs_live.app.qt import QtGui, QtWidgets
from aswaxs_live.tools.online_reducer.app import MainWindow
from aswaxs_live.tools.viewer import ViewerWindow
from aswaxs_live.tools.viewer.curves import ViewCurve
from types import SimpleNamespace
from test_viewer_workspace import _analysis


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dashboard(tmp_path: Path, monkeypatch) -> dashboard.DashboardWindow:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    return dashboard.DashboardWindow()


def test_viewer_window_is_the_online_window(app) -> None:
    assert ViewerWindow is MainWindow
    window = ViewerWindow()
    assert window.windowTitle() == "FrameByFrame Viewer"
    texts = [action.text() for action in window.file_menu.actions()]
    assert {"Open HDF5…", "Open Folder…", "Save Processed…", "Acquisition Setup..."} <= set(texts)
    window.close()


def test_dashboard_both_actions_open_same_window(app, tmp_path: Path, monkeypatch) -> None:
    window = _dashboard(tmp_path, monkeypatch)
    window.open_online_reducer()
    viewer = window.viewer_window
    assert isinstance(viewer, MainWindow) and viewer.isVisible()
    window.open_h5_iq_viewer()
    assert window.viewer_window is viewer
    window.open_h5_structure_viewer()
    assert window.viewer_window is viewer
    assert viewer.analysis_workspace.tabs.currentWidget() is viewer.analysis_workspace.metadata_panel
    viewer.close()
    window.close()


def test_open_task_files(app, tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "task_out"
    output.mkdir()
    _analysis(output)
    window = _dashboard(tmp_path, monkeypatch)
    task = SimpleNamespace(output_path=output)  # the Dashboard reads only output_path
    window.open_h5_iq_viewer_for_task(task)
    panel = window.viewer_window.analysis_workspace.files_panel
    assert panel.wait_for_loads()
    assert len(panel.curves) == 2
    window.viewer_window.close()
    window.close()


def test_close_asks_when_unsaved(app, monkeypatch) -> None:
    window = ViewerWindow()
    window.show()
    q = np.linspace(0.01, 0.3, 10)
    window.analysis_workspace.processed_panel.add([ViewCurve("kept", q, np.ones(10), None, "SAXS", "monitor")])
    asked: list[str] = []

    def answer(*args, **kwargs):
        asked.append(args[1] if len(args) > 1 else "")
        return QtWidgets.QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", answer)
    event = QtGui.QCloseEvent()
    window.closeEvent(event)
    assert asked and not event.isAccepted()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Discard)
    event = QtGui.QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()


def test_open_files_and_metadata(app, tmp_path: Path) -> None:
    window = ViewerWindow()
    path = _analysis(tmp_path)
    window.open_files([path])
    assert window.analysis_workspace.files_panel.wait_for_loads()
    window.open_metadata_tab(path)
    workspace = window.analysis_workspace
    assert workspace.tabs.currentWidget() is workspace.metadata_panel
    assert workspace.metadata_panel.current_path == path
    window.close()


def test_raw_frames_use_the_online_setup_calibration(app, tmp_path: Path) -> None:
    window = ViewerWindow()
    poni, mask = tmp_path / "s.poni", tmp_path / "s.npy"
    window.config.pil300k_poni, window.config.pil300k_mask = str(poni), str(mask)
    window.config.npt = 321
    window._apply_raw_calibrations()
    reducer = window.analysis_workspace.raw_reducer
    assert reducer.calibrations["Pil300K"] == (str(poni), str(mask)) and reducer.npt == 321
    window.close()


def test_close_while_running_asks_and_can_keep_running(app, monkeypatch) -> None:
    """Closing the viewer opened from the Dashboard must not stop a live scan without asking."""
    dashboard_stand_in = QtWidgets.QWidget()
    dashboard_stand_in.show()
    window = ViewerWindow()
    window.show()
    window._running = True  # a live reduction is going on
    offered: list[bool] = []
    stopped: list[bool] = []
    monkeypatch.setattr(window, "stop", lambda: stopped.append(True))
    for choice, accepted, visible in (("cancel", False, True), ("hide", False, False)):
        monkeypatch.setattr(window, "_ask_close_running", lambda can_hide, c=choice: (offered.append(can_hide), c)[1])
        window.show()
        event = QtGui.QCloseEvent()
        window.closeEvent(event)
        assert event.isAccepted() is accepted and window.isVisible() is visible
    assert offered == [True, True] and not stopped
    dashboard_stand_in.close()
    window._running = False
    window.close()
