"""Glassy-carbon calibration q range: a task setting shown on the Task Builder's step 5 (6.21.0)."""

from __future__ import annotations

from aswaxs_live.workflows import queue
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec


def _task(**extra) -> TaskSpec:
    return TaskSpec("t", "raw", "out", 3, 5, 10, "a.poni", "a.npy", "b.poni", "b.npy", asaxs_pairs=[AsaxsPair("Au", 5, 4)], **extra)


def test_old_tasks_keep_the_former_fixed_range() -> None:
    payload = queue.task_to_json(_task())
    for key in ("gc_q_min", "gc_q_max"):
        del payload[key]
    old = queue.task_from_json(payload)
    assert old.gc_q_range == (0.03, 0.20)
    assert queue.task_corrections_record(old, "stitching", None)["gc_q_range"] == [0.03, 0.20]  # old files still match


def test_the_task_range_reaches_the_corrections() -> None:
    task = _task(gc_q_min=0.25, gc_q_max=0.05)  # entered backwards: sorted
    assert task.gc_q_range == (0.05, 0.25)
    assert queue.task_corrections_record(task, "stitching", None)["gc_q_range"] == [0.05, 0.25]
    assert tuple(queue._stitched_asaxs_settings(task).gc_q_range) == (0.05, 0.25)
    assert queue._task_summary(task, 1.0, "now")["thickness"]["gc_q_range"] == [0.05, 0.25]
    assert queue.task_from_json(queue.task_to_json(task)).gc_q_range == (0.05, 0.25)


def test_step_five_shows_and_edits_the_range(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    assert (window.gc_q_min_spin.value(), window.gc_q_max_spin.value()) == (0.04, 0.07)  # default since 6.24.0
    assert window.group_roles_box.isAncestorOf(window.gc_q_min_spin)  # in the group-roles box of "Samples & Finish"
    window.gc_q_min_spin.setValue(0.05)
    window.gc_q_max_spin.setValue(0.30)
    task = window.builder_task()
    assert task.gc_q_range == (0.05, 0.30)
    window.gc_q_min_spin.setValue(0.03)
    window.populate_builder_from_task(task)
    assert (window.gc_q_min_spin.value(), window.gc_q_max_spin.value()) == (0.05, 0.30)
    window.close()
