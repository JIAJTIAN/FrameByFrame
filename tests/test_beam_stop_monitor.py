"""6.21.1: one beam-stop monitor per setup. SAXS in (alone or with WAXS): SPDS for every detector; WAXS alone: WPDS."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.online_reducer import app as app_module
from aswaxs_live.tools.online_reducer.config import MODE_SAXS_WAXS, MODE_SINGLE, OnlineConfig
from aswaxs_live.workflows import queue
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec, default_monitor_key


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_default_monitor_follows_the_detectors_in_use() -> None:
    assert default_monitor_key("both") == "SPDS"
    assert default_monitor_key("pil300k") == "SPDS"
    assert default_monitor_key("eig1m") == "WPDS"


def test_online_pair_mode_normalizes_both_detectors_by_one_monitor(tmp_path: Path) -> None:
    config = OnlineConfig(detector_mode=MODE_SAXS_WAXS)
    assert [setup.monitor_key for setup in config.detectors()] == ["SPDS", "SPDS"]

    old = tmp_path / "settings.json"  # saved before 6.21.1: one key per detector
    payload = {"detector_mode": MODE_SAXS_WAXS, "pil300k_monitor_key": "SPD", "eig1m_monitor_key": "WPDS"}
    old.write_text(json.dumps(payload), encoding="utf-8")
    assert [setup.monitor_key for setup in OnlineConfig.load(old).detectors()] == ["SPD", "SPD"]


def test_online_window_has_one_pair_monitor_and_per_detector_single_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _app()
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "online_reducer_settings.json")
    monkeypatch.setattr(app_module, "legacy_settings_file", lambda _name: tmp_path / "none.json")
    window = app_module.MainWindow()
    try:
        assert not hasattr(window, "pil_monitor") and not hasattr(window, "eig_monitor")
        assert window.pair_monitor.text() == "SPDS"
        names = [window.pair_monitor.itemText(i) for i in range(window.pair_monitor.count())]
        assert names[:2] == ["SPDS", "WPDS"]  # not limited to one detector's diode
        window.pair_monitor.setText("I0")
        config = window._config_from_ui()
        assert [setup.monitor_key for setup in config.detectors()] == ["I0", "I0"]

        window.detector_mode.setCurrentIndex(window.detector_mode.findData(MODE_SINGLE))
        window.single_detector.setCurrentIndex(window.single_detector.findData("Eig1M"))
        assert window.single_monitor.text() == "WPDS"  # WAXS alone: its own beam stop, not the pair's I0
        assert window.single_monitor.findText("SPDS") >= 0
        window.single_detector.setCurrentIndex(window.single_detector.findData("Pil300K"))
        assert window.single_monitor.text() == "SPDS"
    finally:
        window.close()


@pytest.fixture
def dashboard_window(tmp_path, monkeypatch):
    from aswaxs_live.app import dashboard

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    _app()
    window = dashboard.DashboardWindow()
    yield window
    window.close()


def _set_mode(window, mode: str) -> None:
    window.detector_mode_combo.setCurrentIndex(window.detector_mode_combo.findData(mode))


def test_task_builder_monitor_follows_the_detector_mode(dashboard_window) -> None:
    window = dashboard_window
    assert window.monitor_combo.currentText() == "SPDS"
    assert "SAXS beam stop" in window.monitor_note.text()
    task = window.builder_task()
    assert (task.pil300k_monitor_key, task.eig1m_monitor_key) == ("SPDS", "SPDS")

    _set_mode(window, "eig1m")
    assert window.monitor_combo.currentText() == "WPDS"
    assert window.builder_task().eig1m_monitor_key == "WPDS"
    _set_mode(window, "pil300k")
    assert window.monitor_combo.currentText() == "SPDS"

    window.monitor_combo.setCurrentText("I0")  # chosen by hand: kept when the mode changes
    _set_mode(window, "both")
    assert window.monitor_combo.currentText() == "I0"
    assert window.builder_task().eig1m_monitor_key == "I0"


def test_an_old_task_with_two_monitors_loads_with_the_shared_one_and_says_so(dashboard_window) -> None:
    window = dashboard_window
    old = TaskSpec("t", "raw", "out", 3, 5, 10, "a.poni", "a.npy", "b.poni", "b.npy",
                   asaxs_pairs=[AsaxsPair("Au", 5, 4)], pil300k_monitor_key="SPDS", eig1m_monitor_key="WPDS")
    assert queue.task_from_json(queue.task_to_json(old)).eig1m_monitor_key == "WPDS"  # queued tasks keep theirs
    window.populate_builder_from_task(old)
    assert window.monitor_combo.currentText() == "SPDS"
    assert "WPDS" in window.statusBar().currentMessage()
    assert window.builder_task().eig1m_monitor_key == "SPDS"
