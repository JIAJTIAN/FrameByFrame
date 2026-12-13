import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
from pathlib import Path

from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets

from aswaxs_live.app import dashboard
from aswaxs_live.workflows.queue import TaskSpec


_APP: QtWidgets.QApplication | None = None


def _app() -> QtWidgets.QApplication:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def test_task_builder_uses_guided_pages(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window.show()
    window.tabs.setCurrentIndex(0)
    app.processEvents()

    assert window.tabs.tabText(0) == "Task Builder"
    assert window.tabs.tabText(1) == "Dashboard"
    assert window.builder_step_titles == ["Task Type", "Sequence", "Raw Data", "Calibration", "Samples & Finish"]
    assert window.builder_stack.count() == 5
    assert window.builder_stack.currentIndex() == 0
    assert not window.builder_back_button.isEnabled()
    type_page = window.builder_stack.widget(0)
    assert window.detector_mode_combo in type_page.findChildren(QtWidgets.QComboBox)
    assert window.raw_folder_edit in window.builder_stack.widget(2).findChildren(QtWidgets.QLineEdit)
    assert window.output_dir_edit in window.builder_stack.widget(2).findChildren(QtWidgets.QLineEdit)

    sample_folder = tmp_path / "example_sample"
    window.raw_folder_edit.setText(str(sample_folder))
    window.builder_next_button.click()
    window.builder_next_button.click()
    assert window.builder_stack.currentIndex() == 2
    assert window.task_name_edit.text() == ""
    window.builder_next_button.click()
    assert window.task_name_edit.text() == "example_sample"
    assert window.builder_stack.currentIndex() == 3

    for expected_page in range(4, 5):
        window.builder_next_button.click()
        app.processEvents()
        assert window.builder_stack.currentIndex() == expected_page

    assert window.builder_next_button.isHidden()
    assert not window.add_task_button.isHidden()
    assert window.update_task_button.isHidden()

    window.editing_index = 0
    window._set_builder_step(4)
    assert window.add_task_button.isHidden()
    assert not window.update_task_button.isHidden()
    labels = {label.text() for label in window.findChildren(QtWidgets.QLabel)}
    assert "Sample thickness" in labels
    assert "Capillary thickness" not in labels
    calibration_labels = {label.text() for label in window.builder_stack.widget(3).findChildren(QtWidgets.QLabel)}
    sample_labels = {label.text() for label in window.builder_stack.widget(4).findChildren(QtWidgets.QLabel)}
    assert "GC group" not in calibration_labels
    assert "Air group" not in calibration_labels
    assert "Empty group" not in calibration_labels
    assert "GC group" in sample_labels
    assert "Air group" in sample_labels
    assert "Empty group" in sample_labels
    window.close()


def test_toolbar_does_not_bypass_wizard(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()

    queue_toolbar = next(toolbar for toolbar in window.findChildren(QtWidgets.QToolBar) if toolbar.windowTitle() == "Queue")
    assert window.add_to_queue_action not in queue_toolbar.actions()
    window.close()


def test_task_builder_step_buttons_jump_directly(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    sample_folder = tmp_path / "direct_jump_sample"
    window.raw_folder_edit.setText(str(sample_folder))

    calibration_button = next(
        button for button in window.builder_step_buttons if button.text() == "4. Calibration"
    )
    calibration_button.click()
    app.processEvents()

    assert window.builder_stack.currentIndex() == 3
    assert window.task_name_edit.text() == "direct_jump_sample"
    assert calibration_button.property("current") is True
    assert window.builder_step_buttons[0].property("current") is False
    window.builder_step_buttons[1].click()
    app.processEvents()
    assert window.builder_stack.currentIndex() == 1
    window.close()


def test_needs_attention_tooltip_shows_validation_reasons(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    task = TaskSpec(
        task_name="bad_task",
        raw_folder=str(tmp_path / "raw"),
        output_dir=str(tmp_path / "out"),
        num_energies=1,
        num_groups=1,
        num_frames=1,
        pil300k_poni="",
        pil300k_mask="",
        eig1m_poni="",
        eig1m_mask="",
        status="Needs Attention",
        message="Pil300K: no files; Pil300K PONI missing; Pil300K mask missing",
    )

    tooltip = window._task_tooltip(task)

    assert "Status: Needs Attention" in tooltip
    assert "Needs attention:" in tooltip
    assert "- Pil300K: no files" in tooltip
    assert "- Pil300K PONI missing" in tooltip
    assert "Task information:" in tooltip
    window.close()


def test_calibration_step_auto_scans_monitor_pvs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    raw = tmp_path / "sample"
    pil = raw / "Pil300K"
    eig = raw / "Eig1M"
    pil.mkdir(parents=True)
    eig.mkdir(parents=True)
    with h5py.File(pil / "pil_0001.h5", "w") as handle:
        handle.create_dataset("/entry/instrument/NDAttributes/OLD_SPDS", data=1.0)
    with h5py.File(eig / "eig_0001.h5", "w") as handle:
        handle.create_dataset("/entry/instrument/NDAttributes/OLD_WPDS", data=1.0)

    app = _app()
    window = dashboard.DashboardWindow()
    window.raw_folder_edit.setText(str(raw))
    for _step in range(3):
        window.builder_next_button.click()
        app.processEvents()

    assert window.builder_stack.currentIndex() == 3
    assert window.pil_monitor_combo.findText("OLD_SPDS") >= 0
    assert window.eig_monitor_combo.findText("OLD_WPDS") >= 0
    sequence_page = window.builder_stack.widget(1)
    calibration_page = window.builder_stack.widget(3)
    assert window.scan_monitor_button in calibration_page.findChildren(QtWidgets.QPushButton)
    assert window.scan_monitor_button not in sequence_page.findChildren(QtWidgets.QPushButton)
    window.close()


def test_raw_file_lists_show_names_but_retain_complete_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    paths = [str(tmp_path / "sample" / "Pil300K" / f"frame_{index:05d}.h5") for index in range(1000)]

    window._set_files_edit(window.pil_files_edit, paths)
    app.processEvents()

    assert window.pil_files_edit.model().rowCount() == 1000
    first = window.pil_files_edit.model().index(0, 0)
    assert first.data() == "frame_00000.h5"
    assert first.data(QtCore.Qt.ToolTipRole) == paths[0]
    assert first.data(dashboard.FILE_TIME_ROLE) == ""
    assert window._files_from_edit(window.pil_files_edit) == paths
    window.close()


def test_raw_file_lists_show_when_each_file_was_written(tmp_path, monkeypatch) -> None:
    import os
    from datetime import datetime

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    folder = tmp_path / "sample" / "Eig1M"
    folder.mkdir(parents=True)
    written = [datetime(2026, 4, 15, 1, 18, 55), datetime(2026, 4, 15, 1, 19, 5), datetime(2026, 4, 15, 2, 4, 5)]
    paths = []
    for index, moment in enumerate(written):
        path = folder / f"S_{index:04d}.h5"
        path.write_bytes(b"")
        os.utime(path, (moment.timestamp(), moment.timestamp()))
        paths.append(str(path))

    window._set_files_edit(window.eig_files_edit, paths)
    app.processEvents()
    model = window.eig_files_edit.model()
    rows = [model.index(row, 0) for row in range(3)]

    assert [row.data() for row in rows] == ["S_0000.h5", "S_0001.h5", "S_0002.h5"]
    assert [row.data(dashboard.FILE_TIME_ROLE) for row in rows] == [
        "2026-04-15 01:18:55",
        "2026-04-15 01:19:05",
        "2026-04-15 02:04:05",
    ]
    assert rows[0].data(QtCore.Qt.ToolTipRole) == f"{paths[0]}\nWritten 2026-04-15 01:18:55"
    assert rows[1].data(QtCore.Qt.ToolTipRole).endswith("10 s after the file above")
    assert rows[2].data(QtCore.Qt.ToolTipRole).endswith("45 min after the file above")
    assert window._files_from_edit(window.eig_files_edit) == paths
    window.eig_files_edit.grab()  # paints through the delegate
    window.close()


def test_check_timing_button_marks_where_the_measurement_was_interrupted(tmp_path, monkeypatch) -> None:
    import os

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    folder = tmp_path / "sample" / "Pil300K"
    folder.mkdir(parents=True)
    start = 1_776_233_935.0
    stamps = [start + 30.0 * index for index in range(31)] + [start + 900.0 + 2700.0 + 30.0 * index for index in range(1, 30)]
    paths = []
    for index, stamp in enumerate(stamps, start=1):
        path = folder / f"S_{index:04d}.h5"
        path.write_bytes(b"")
        os.utime(path, (stamp, stamp))
        paths.append(str(path))
    view = window.pil_files_edit
    label = window.pil_interruption_label

    window._set_files_edit(view, paths)
    app.processEvents()
    # Not run on its own: nothing is checked until the button is pressed.
    assert view.file_model.timing is None
    assert view.model().index(30, 0).data(dashboard.FILE_BREAK_ROLE) is None
    assert label.isHidden()

    button = next(b for b in window.findChildren(QtWidgets.QPushButton) if b.text() == "Check Timing" and "Pil300K" in b.toolTip())
    button.click()
    app.processEvents()

    assert [found.row for found in view.file_model.timing.breaks] == [30]
    assert view.model().index(30, 0).data(dashboard.FILE_BREAK_ROLE) == 2730.0
    assert view.model().index(31, 0).data(dashboard.FILE_BREAK_ROLE) is None
    assert "Measurement interrupted after this file" in view.model().index(30, 0).data(QtCore.Qt.ToolTipRole)
    assert not label.isHidden()
    assert "Measurement interrupted once" in label.text() and "S_0031.h5" in label.text()
    view.grab()  # paints the marked row

    label.linkActivated.emit("30")
    assert view.currentIndex().row() == 30

    # A new file list drops the old result until it is checked again.
    window._set_files_edit(view, paths[:10])
    app.processEvents()
    assert view.file_model.timing is None and label.isHidden()
    window.close()


def _two_detector_run(tmp_path, count: int = 40) -> tuple[list[str], list[str]]:
    lists = []
    for detector in ("Pil300K", "Eig1M"):
        folder = tmp_path / "sample" / detector
        folder.mkdir(parents=True)
        paths = []
        for index in range(1, count + 1):
            path = folder / f"S_{index:04d}.h5"
            path.write_bytes(b"raw")
            paths.append(str(path))
        lists.append(paths)
    return lists[0], lists[1]


def _select_rows(view, rows) -> None:
    selection = QtCore.QItemSelection()
    for row in rows:
        selection.select(view.model().index(row, 0), view.model().index(row, 0))
    view.selectionModel().select(selection, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect)


def test_dual_detector_lists_share_selection_and_removal(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window.detector_mode_combo.setCurrentIndex(window.detector_mode_combo.findData("both"))
    pil, eig = _two_detector_run(tmp_path)
    window._set_files_edit(window.pil_files_edit, pil)
    window._set_files_edit(window.eig_files_edit, eig)
    app.processEvents()

    # Repeated measurement after an interruption: files 32-36 in both detectors.
    _select_rows(window.pil_files_edit, range(31, 36))
    assert window.eig_files_edit.selected_names() == [f"S_{index:04d}.h5" for index in range(32, 37)]

    remove = next(b for b in window.findChildren(QtWidgets.QPushButton) if b.text() == "Remove Selected" and "Pil300K" in b.toolTip())
    remove.click()
    app.processEvents()

    names = [f"S_{index:04d}.h5" for index in range(1, 41) if not 32 <= index <= 36]
    assert [dashboard._file_basename(path) for path in window._files_from_edit(window.pil_files_edit)] == names
    assert [dashboard._file_basename(path) for path in window._files_from_edit(window.eig_files_edit)] == names
    assert window.pil_count_label.text().startswith("Pil300K: 35 selected,")
    assert window.eig_count_label.text().startswith("Eig1M: 35 selected,")
    assert all(Path(path).read_bytes() == b"raw" for path in pil + eig)  # files on disk untouched

    window.undo_remove_files("Eig1M")
    app.processEvents()
    assert window._files_from_edit(window.pil_files_edit) == pil
    assert window._files_from_edit(window.eig_files_edit) == eig

    # The Delete key in the Eig1M list removes from both lists as well.
    _select_rows(window.eig_files_edit, [0])
    window.eig_files_edit.setFocus()
    press = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Delete, QtCore.Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(window.eig_files_edit, press)
    app.processEvents()
    assert len(window._files_from_edit(window.pil_files_edit)) == 39
    assert len(window._files_from_edit(window.eig_files_edit)) == 39

    # Removing every file would turn the list into "use the whole folder": refused.
    window.pil_files_edit.selectAll()
    window.remove_selected_files("Pil300K")
    assert len(window._files_from_edit(window.pil_files_edit)) == 39
    window.close()


def test_single_detector_list_selection_is_not_mirrored(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window.detector_mode_combo.setCurrentIndex(window.detector_mode_combo.findData("pil300k"))
    pil, eig = _two_detector_run(tmp_path, count=10)
    window._set_files_edit(window.pil_files_edit, pil)
    window._set_files_edit(window.eig_files_edit, eig)
    app.processEvents()

    _select_rows(window.pil_files_edit, [2, 3])
    assert window.eig_files_edit.selected_names() == []
    window.remove_selected_files("Pil300K")
    assert len(window._files_from_edit(window.pil_files_edit)) == 8
    assert window._files_from_edit(window.eig_files_edit) == eig
    window.close()


def test_check_timing_lists_the_raw_folder_when_no_files_were_chosen(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    pil, _eig = _two_detector_run(tmp_path, count=12)
    window.raw_folder_edit.setText(str(tmp_path / "sample"))
    app.processEvents()
    assert window._files_from_edit(window.pil_files_edit) == []

    window.check_detector_timing("Pil300K")
    app.processEvents()

    assert [Path(path) for path in window._files_from_edit(window.pil_files_edit)] == [Path(path) for path in pil]
    assert window.pil_files_edit.file_model.timing is not None
    window.close()


def test_poni_and_mask_dialogs_open_in_the_data_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    experiment = tmp_path / "beamtime"
    sample = experiment / "AuSiO2"
    (sample / "Pil300K").mkdir(parents=True)
    old = tmp_path / "old_beamtime"
    old.mkdir()
    (old / "SAXS_poni.poni").write_text("")
    window.pil_poni_edit.setText(str(old / "SAXS_poni.poni"))  # left over from an earlier beamtime
    window.raw_folder_edit.setText(str(sample))
    app.processEvents()
    opened: list[str] = []
    answer = {"path": ""}

    def fake_dialog(_parent, _title, start, _filter):
        opened.append(start)
        return answer["path"], ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", fake_dialog)

    window.browse_calibration_file(window.pil_poni_edit, "Choose Pil300K PONI", "PONI files (*.poni)")
    (experiment / "SAXS_poni.poni").write_text("")  # PONI and masks shared one level up
    window.browse_calibration_file(window.pil_mask_edit, "Choose Pil300K mask", "Mask files (*.msk)")
    window.raw_folder_edit.clear()
    window.browse_calibration_file(window.pil_poni_edit, "Choose Pil300K PONI", "PONI files (*.poni)")
    assert opened == [str(sample), str(experiment), str(old)]

    # Once a PONI or mask is picked, the next dialogs open in that folder.
    picked = tmp_path / "calibration_1211"
    picked.mkdir()
    answer["path"] = str(picked / "WAXS_poni.poni")
    window.raw_folder_edit.setText(str(sample))
    window.browse_calibration_file(window.eig_poni_edit, "Choose Eig1M PONI", "PONI files (*.poni)")
    answer["path"] = ""
    window.browse_calibration_file(window.eig_mask_edit, "Choose Eig1M mask", "Mask files (*.msk)")
    window.clear_builder()  # also for the next task
    window.browse_calibration_file(window.pil_mask_edit, "Choose Pil300K mask", "Mask files (*.msk)")

    assert opened[3:] == [str(experiment), str(picked), str(picked)]
    window.close()


def test_new_task_keeps_the_previous_poni_and_mask_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    files = [str(tmp_path / name) for name in ("SAXS.poni", "SAXS.msk", "WAXS.poni", "WAXS.msk")]
    edits = [window.pil_poni_edit, window.pil_mask_edit, window.eig_poni_edit, window.eig_mask_edit]
    for edit, value in zip(edits, files):
        edit.setText(value)
    window.task_name_edit.setText("sample_1")
    window.raw_folder_edit.setText(str(tmp_path / "sample_1"))

    window.clear_builder()
    app.processEvents()

    assert [edit.text() for edit in edits] == files
    assert window.task_name_edit.text() == "" and window.raw_folder_edit.text() == ""

    # Fields emptied by hand: take them from the last task in the queue.
    for edit in edits:
        edit.clear()
    window.tasks.append(
        TaskSpec(
            task_name="queued",
            raw_folder=str(tmp_path),
            output_dir=str(tmp_path / "out"),
            num_energies=1,
            num_groups=1,
            num_frames=1,
            pil300k_poni=files[0],
            pil300k_mask=files[1],
            eig1m_poni=files[2],
            eig1m_mask=files[3],
        )
    )
    window.clear_builder()
    assert [edit.text() for edit in edits] == files
    window.close()


def test_compact_dashboard_drawers_and_single_detector_panels(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window.show()
    window.tabs.setCurrentIndex(1)
    app.processEvents()

    assert not window.lower_tabs.isVisible()
    window.log_drawer_button.setChecked(True)
    app.processEvents()
    assert window.lower_tabs.isVisible()
    assert window.lower_tabs.currentWidget() is window.log_panel
    window.log_drawer_button.setChecked(False)
    assert not window.lower_tabs.isVisible()

    window.tabs.setCurrentIndex(0)
    window._set_builder_step(0)
    window._set_detector_mode("pil300k")
    app.processEvents()
    assert not window.pil_raw_group.isHidden()
    assert window.eig_raw_group.isHidden()
    assert not window.pil_calibration_group.isHidden()
    assert window.eig_calibration_group.isHidden()
    window.close()


def test_sequence_summary_and_navigation_follow_selected_mode(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window.energy_spin.setValue(20)
    window.group_spin.setValue(6)
    window.frame_spin.setValue(100)
    window._set_detector_mode("both")
    window._set_builder_step(1)
    app.processEvents()

    assert "12,000 frame file(s) per detector" in window.sequence_summary_label.text()
    assert "24,000 total" in window.sequence_summary_label.text()
    assert window.builder_back_button.text() == "Back: Task Type"
    assert window.builder_next_button.text() == "Next: Raw Data"

    window._set_detector_mode("pil300k")
    assert "12,000 total" in window.sequence_summary_label.text()
    window.close()


def test_raw_step_checks_file_count_against_sequence(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window._set_reduction_mode("asaxs")
    window._set_detector_mode("pil300k")
    window.energy_spin.setValue(2)
    window.group_spin.setValue(3)
    window.frame_spin.setValue(4)
    window._set_builder_step(window.BUILDER_RAW_STEP)
    app.processEvents()
    assert "<b>24</b> files per detector" in window.raw_expected_label.text()

    files = [str(tmp_path / "s" / "Pil300K" / f"f_{index:05d}.h5") for index in range(23)]
    window._set_files_edit(window.pil_files_edit, files)
    app.processEvents()
    assert "23 selected, the sequence needs 24 (1 missing)" in window.pil_count_label.text()

    window.frame_spin.setValue(3)  # the sequence changed on the step before: the check follows
    window.group_spin.setValue(1)
    window.energy_spin.setValue(23)
    window.frame_spin.setValue(1)
    app.processEvents()
    assert "23 selected, matches the sequence" in window.pil_count_label.text()
    window.close()


def _pair_rows(window) -> list[tuple[str, ...]]:
    return [
        tuple(window._table_text(window.pair_table, row, column) for column in range(4))
        for row in range(window.pair_table.rowCount())
    ]


def test_sample_pairs_start_as_one_empty_row_without_memory(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "LEGACY_BUILDER_SETTINGS_PATH", tmp_path / "legacy.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    _app()
    window = dashboard.DashboardWindow()
    assert _pair_rows(window) == [("", "", "", "")]

    window._set_pair_rows([("Au", "5", "4", "")])
    window.clear_pair_rows()
    assert _pair_rows(window) == [("", "", "", "")]

    window._set_pair_rows([("Au", "5", "4", "")])
    window.reset_builder_to_defaults()
    assert _pair_rows(window) == [("", "", "", "")]


def test_new_task_keeps_the_last_sample_names(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = _app()
    window = dashboard.DashboardWindow()
    window._set_pair_rows([("Au_A", "5", "4", "2"), ("Au_B", "6", "4", "")])
    window.set_saxs_group_names(["", "film A", "film B"])
    window.save_builder_settings()

    window.clear_builder()
    app.processEvents()
    assert _pair_rows(window) == [("Au_A", "5", "4", "2"), ("Au_B", "6", "4", "")]
    assert window._saxs_group_name_values[:3] == ["", "film A", "film B"]

    # Remembered across a restart too. (Save now: windows left open by other tests
    # may have flushed their own autosave into this test's settings file.)
    window.save_builder_settings()
    reopened = dashboard.DashboardWindow()
    assert _pair_rows(reopened) == [("Au_A", "5", "4", "2"), ("Au_B", "6", "4", "")]

    # Emptied by hand: the last queued task's names are used.
    window.clear_pair_rows()
    window.set_saxs_group_names([])
    window.tasks.append(
        TaskSpec(
            task_name="queued",
            raw_folder=str(tmp_path),
            output_dir=str(tmp_path / "out"),
            num_energies=20,
            num_groups=13,
            num_frames=1,
            pil300k_poni="",
            pil300k_mask="",
            eig1m_poni="",
            eig1m_mask="",
            asaxs_pairs=[dashboard.AsaxsPair("Pt", 7, 4, energy_offset_ev=None)],
        )
    )
    window.clear_builder()
    assert _pair_rows(window) == [("Pt", "7", "4", "")]


def test_the_old_example_pairs_are_not_taken_as_remembered_names(tmp_path, monkeypatch) -> None:
    import json

    settings = tmp_path / "builder.json"
    settings.write_text(
        json.dumps(
            {
                "pairs": [
                    {"output_name": "10pYb", "sample_group": "5", "solvent_group": "4", "energy_offset_ev": ""},
                    {"output_name": "5pYb", "sample_group": "6", "solvent_group": "4", "energy_offset_ev": ""},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", settings)
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    _app()
    window = dashboard.DashboardWindow()
    assert _pair_rows(window) == [("", "", "", "")]
