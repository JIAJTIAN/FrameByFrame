"""Each task gets its own output folder: copied, pasted and renamed tasks no longer overwrite another's files (6.18.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from aswaxs_live.workflows.queue import output_folder_users, separate_output_dir, task_to_json
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec, task_output_dir


def _task(tmp_path: Path, name: str, output: Path | None = None) -> TaskSpec:
    raw = tmp_path / "2026Jun" / "Er_ASWAXS_1"
    return TaskSpec(
        task_name=name,
        raw_folder=str(raw),
        output_dir=str(output if output is not None else task_output_dir(raw, name)),
        num_energies=1,
        num_groups=10,
        num_frames=1,
        pil300k_poni="",
        pil300k_mask="",
        eig1m_poni="",
        eig1m_mask="",
        asaxs_pairs=[AsaxsPair("10pEr", 6, 4)],
    )


def test_default_folder_is_the_raw_folder_name_or_a_task_subfolder(tmp_path: Path) -> None:
    raw = tmp_path / "2026Jun" / "Er_ASWAXS_1"
    extracted = tmp_path / "2026Jun" / "Extracted" / "Er_ASWAXS_1"
    assert task_output_dir(raw, "Er_ASWAXS_1") == extracted  # unchanged layout for the usual task
    assert task_output_dir(raw, "") == extracted
    assert task_output_dir(raw, "Er 2026 Jun") == extracted / "Er_2026_Jun"


def test_folder_users_come_from_the_queue_and_from_earlier_runs_on_disk(tmp_path: Path) -> None:
    shared = tmp_path / "2026Jun" / "Extracted" / "Er_ASWAXS_1"
    first = _task(tmp_path, "Er_ASWAXS_1")
    second = _task(tmp_path, "Er_2026_Jun", output=shared)
    assert output_folder_users(second, [first, second]) == ["Er_ASWAXS_1"]
    assert output_folder_users(first, [first]) == []  # its own analysis file is not a conflict
    shared.mkdir(parents=True)
    (shared / "Er_ASWAXS_1_analysis.h5").write_bytes(b"")
    assert output_folder_users(second, []) == ["Er_ASWAXS_1"]
    assert output_folder_users(first, []) == []
    assert separate_output_dir(second, "Er_ASWAXS_1") == shared / "Er_2026_Jun"


def test_separate_folder_for_a_copy_of_a_task_in_its_own_subfolder_or_elsewhere(tmp_path: Path) -> None:
    copy = _task(tmp_path, "Er_2026_Jun_copy", output=tmp_path / "2026Jun" / "Extracted" / "Er_ASWAXS_1" / "Er_2026_Jun")
    assert separate_output_dir(copy, "Er_2026_Jun") == tmp_path / "2026Jun" / "Extracted" / "Er_ASWAXS_1" / "Er_2026_Jun_copy"
    manual = _task(tmp_path, "B", output=tmp_path / "mine" / "A")
    assert separate_output_dir(manual, "A") == tmp_path / "mine" / "B"
    assert separate_output_dir(_task(tmp_path, "B", output=tmp_path / "mine"), "A") == tmp_path / "mine" / "B"


def _window(tmp_path: Path, monkeypatch):
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return dashboard.DashboardWindow()


def test_renaming_in_the_builder_moves_the_default_folder_but_not_a_chosen_one(tmp_path: Path, monkeypatch) -> None:
    window = _window(tmp_path, monkeypatch)
    raw = tmp_path / "2026Jun" / "Er_ASWAXS_1"
    raw.mkdir(parents=True)
    window.task_name_edit.setText("Er_ASWAXS_1")
    window.raw_folder_edit.setText(str(raw))
    window._update_auto_output_dir(force=True)
    extracted = tmp_path / "2026Jun" / "Extracted" / "Er_ASWAXS_1"
    assert Path(window.output_dir_edit.text()) == extracted
    window.task_name_edit.setText("Er_2026_Jun")
    assert Path(window.output_dir_edit.text()) == extracted / "Er_2026_Jun"
    window.task_name_edit.setText("Er_ASWAXS_1")
    assert Path(window.output_dir_edit.text()) == extracted
    window.output_dir_edit.setText(str(tmp_path / "chosen"))
    window.task_name_edit.setText("Other")
    assert Path(window.output_dir_edit.text()) == tmp_path / "chosen"
    window.close()


def test_duplicate_and_paste_give_the_new_task_its_own_folder(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets

    window = _window(tmp_path, monkeypatch)
    original = _task(tmp_path, "Er_ASWAXS_1")
    window.tasks = [original]
    window.refresh_queue(select_row=0)
    window.duplicate_selected_task()
    copy = window.tasks[1]
    assert copy.task_name == "Er_ASWAXS_1_copy"
    assert copy.output_path == (original.output_path / "Er_ASWAXS_1_copy").resolve()

    QtWidgets.QApplication.clipboard().setText(json.dumps({"tasks": [task_to_json(original)]}))
    window.refresh_queue(select_row=1)
    window.paste_tasks()
    pasted = window.tasks[2]
    assert pasted.task_name == "Er_ASWAXS_1_2"
    assert pasted.output_path == (original.output_path / "Er_ASWAXS_1_2").resolve()
    assert len({task.output_path for task in window.tasks}) == 3
    window.close()


def test_adding_a_task_into_a_used_folder_asks_first(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets

    window = _window(tmp_path, monkeypatch)
    shared = tmp_path / "2026Jun" / "Extracted" / "Er_ASWAXS_1"
    window.tasks = [_task(tmp_path, "Er_ASWAXS_1")]
    asked = []

    def choose(label):
        def exec_(box):
            asked.append(box.text())
            next(button for button in box.buttons() if button.text() == label).click()
            return 0
        return exec_

    renamed = _task(tmp_path, "Er_2026_Jun", output=shared)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", choose("Use Own Folder"))
    assert window._settle_output_folder(renamed, window.tasks)
    assert renamed.output_path == (shared / "Er_2026_Jun").resolve()
    assert "Er_ASWAXS_1" in asked[0] and "ASWAXS format" in asked[0]

    kept = _task(tmp_path, "Er_2026_Jun", output=shared)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", choose("Keep Shared Folder"))
    assert window._settle_output_folder(kept, window.tasks)
    assert kept.output_path == shared.resolve()

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", choose("Cancel"))
    assert not window._settle_output_folder(_task(tmp_path, "Er_2026_Jun", output=shared), window.tasks)

    asked.clear()
    assert window._settle_output_folder(_task(tmp_path, "Er_ASWAXS_1"), [])  # same task again: no question
    assert asked == []
    window.close()
