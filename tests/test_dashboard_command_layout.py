"""Dashboard commands follow desktop conventions (6.10.0)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from aswaxs_live.app import dashboard
from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.workflows.queue import TaskSpec


def _window(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return dashboard.DashboardWindow()


def test_menus_toolbar_and_shortcuts(tmp_path, monkeypatch) -> None:
    window = _window(tmp_path, monkeypatch)
    titles = [action.text().replace("&", "") for action in window.menuBar().actions()]
    assert titles == ["File", "Analysis", "Tools", "Help"]
    # Task commands are in the right-click menu; their shortcuts still reach the window.
    for action in (window.copy_task_action, window.remove_task_action, window.run_all_action, window.edit_task_action):
        assert action in window.actions()
    assert window.clear_queue_action in window.file_menu.actions()
    toolbar = window.queue_toolbar.actions()
    assert window.clear_queue_action not in toolbar and window.remove_task_action not in toolbar
    assert toolbar.index(window.new_task_action) < toolbar.index(window.run_all_action) < toolbar.index(window.h5_iq_viewer_action)
    assert window.run_all_action.shortcut().toString() == "F5"
    assert window.stop_current_action.shortcut().toString() == "Shift+F5"
    assert window.save_queue_action.shortcut().toString() == "Ctrl+S"
    assert window.setup_action in window.tools_menu.actions()
    window.close()


def test_commands_follow_selection_and_run_state(tmp_path, monkeypatch) -> None:
    window = _window(tmp_path, monkeypatch)
    assert not window.stop_current_action.isEnabled()
    assert not window.edit_task_action.isEnabled() and not window.run_all_action.isEnabled()
    window.tasks = [
        TaskSpec(task_name="t", raw_folder="raw", output_dir=str(tmp_path / "out"), num_energies=1, num_groups=1,
                 num_frames=1, pil300k_poni="", pil300k_mask="", eig1m_poni="", eig1m_mask="")
    ]
    window.refresh_queue(select_row=0)
    assert window.edit_task_action.isEnabled() and window.run_all_action.isEnabled()
    window.set_queue_locked(True)
    assert window.stop_current_action.isEnabled() and not window.run_all_action.isEnabled()
    assert window.open_output_action.isEnabled()  # reading results is fine while running
    window.set_queue_locked(False)
    assert not window.stop_current_action.isEnabled()
    window.close()
