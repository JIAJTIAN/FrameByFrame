import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.online_reducer.session import curve_file_label, pair_key
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace


_APP: QtWidgets.QApplication | None = None
Q_RANGE = {"Pil300K": (0.005, 0.3), "Eig1M": (0.2, 3.0)}


def _app() -> QtWidgets.QApplication:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def _payload(detector: str, number: int, scan_id: str = "") -> dict:
    """Beamline naming: both detectors write the same file name in their own folder."""
    q = np.geomspace(*Q_RANGE[detector], 40)
    return {
        "detector": detector,
        "experiment_title": "P5W30",
        "scan_id": scan_id,
        "sequence_index": 1,
        "energy_index": 1,
        "group_index": 1,
        "frame_index": 1,
        "source_path": f"/data/ASWAXS/User/P5W30/{detector}/P5W30_S_0140_{number:04d}.h5",
        "q": q,
        "intensity": 1.0 / q,
        "sigma": 0.01 / q,
    }


def _plotted(workspace: OnlineAnalysisWorkspace) -> list[str]:
    workspace.flush_display()  # what the coalescing timer does after DISPLAY_INTERVAL_MS
    return [line.get_label() for line in workspace.curve_axis.get_lines()]


def _pair(number: int) -> list[str]:
    return [f"Pil300K | P5W30_S_0140_{number:04d}.h5", f"Eig1M | P5W30_S_0140_{number:04d}.h5"]


def test_each_curve_is_plotted_at_once_and_joined_by_file_name() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()

    workspace.add_curve(_payload("Pil300K", 1))
    assert _plotted(workspace) == _pair(1)[:1]  # no waiting for WAXS 0001

    workspace.add_curve(_payload("Eig1M", 1))
    assert _plotted(workspace) == _pair(1)  # WAXS joins the row with the same file name

    # SAXS 0002 arrives first: it is shown at once, WAXS 0002 joins it later.
    workspace.add_curve(_payload("Pil300K", 2))
    assert _plotted(workspace) == _pair(2)[:1]

    workspace.add_curve(_payload("Eig1M", 2))
    assert _plotted(workspace) == _pair(2)
    assert workspace.selected_rows() == [1]  # row of exposure 0002
    colors = [line.get_color() for line in workspace.curve_axis.get_lines()]
    assert colors[0] != colors[1]


def test_out_of_order_arrival_still_pairs_by_file_number() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    workspace.add_curve(_payload("Pil300K", 1))
    workspace.add_curve(_payload("Pil300K", 2))
    workspace.add_curve(_payload("Eig1M", 1))
    assert _plotted(workspace) == _pair(1)  # not SAXS 0002 with WAXS 0001: matched by file name
    workspace.add_curve(_payload("Eig1M", 2))
    assert _plotted(workspace) == _pair(2)


def test_plan_start_keeps_earlier_plans_under_their_own_node() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    workspace.add_curve(_payload("Pil300K", 1, "140"))
    workspace.add_curve(_payload("Eig1M", 1, "140"))

    # New plan: SAXS start arrives, SAXS reduces its first file, then the WAXS start arrives.
    workspace.clear_detector("Pil300K", "141")
    workspace.add_curve(_payload("Pil300K", 1, "141"))
    workspace.clear_detector("Eig1M", "141")

    assert len(workspace.store.records) == 3  # plan 140 is kept
    assert [workspace.curve_tree.topLevelItem(i).text(0) for i in range(2)] == ["P5W30 \u00b7 S140", "P5W30 \u00b7 S141"]
    assert workspace.curve_tree.topLevelItem(0).text(1) == "1" and workspace.curve_tree.topLevelItem(0).text(2) == "1"
    assert not workspace.curve_tree.topLevelItem(0).isExpanded()  # older plan collapsed
    assert len(workspace.file_rows()) == 2  # exposure 0001 of each plan
    workspace.add_curve(_payload("Eig1M", 1, "141"))
    assert _plotted(workspace) == _pair(1)
    assert workspace.selected_rows() == [1]  # the new plan's row, not plan 140's

    # Selecting the old plan node plots all of its curves.
    workspace.curve_tree.clearSelection()
    workspace.curve_tree.topLevelItem(0).setSelected(True)
    workspace.plot_button.click()
    assert [line.get_label() for line in workspace.curve_axis.get_lines()] == _pair(1)
    assert len(workspace.selected_indices()) == 2


def test_pair_key_ignores_folder_and_detector_token() -> None:
    assert pair_key("/d/Pil300K/X_S_0140_0001.h5") == pair_key(r"Y:\d\Eig1M\X_S_0140_0001.h5")
    assert pair_key("/d/Pil300K_Sim_0001.h5") == pair_key("/d/Eig1M_Sim_0001.h5")
    assert pair_key("/d/Pil300K_Sim_0001.h5") != pair_key("/d/Eig1M_Sim_0002.h5")


def test_label_is_file_name_with_detector_prefix_only_when_missing() -> None:
    assert curve_file_label("/data/P5W30/Pil300K/P5W30_Pil300K_00012.h5", "Pil300K") == "P5W30_Pil300K_00012.h5"
    assert curve_file_label(r"Y:\ASWAXS\User\scan_00012.h5", "Eig1M") == "Eig1M | scan_00012.h5"


def test_burst_of_frames_draws_only_the_newest_pair_once() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    draws = []
    original = workspace.plot_selected
    workspace.plot_selected = lambda **kw: (draws.append(1), original(**kw))
    for number in range(1, 21):  # 20 pairs arrive before the display timer fires
        workspace.add_curve(_payload("Pil300K", number))
        workspace.add_curve(_payload("Eig1M", number))
    assert draws == []
    assert workspace._display_timer.isActive()
    assert _plotted(workspace) == _pair(20)
    assert draws == [1]
    assert len(workspace.file_rows()) == 20  # one row per exposure


def test_detector_image_updates_in_place_when_its_tab_is_shown() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    meta = {"source_path": "/d/Pil300K/X_S_0140_0001.h5"}
    workspace.update_detector_image("Pil300K", np.ones((8, 6)), meta)
    workspace.flush_display()
    assert "Pil300K" not in workspace._image_artists  # images tab hidden: nothing drawn yet
    workspace.tabs.setCurrentIndex(1)  # switching tab draws the pending image
    first = workspace._image_artists["Pil300K"]
    workspace.update_detector_image("Pil300K", np.full((8, 6), 5.0), {"source_path": "/d/Pil300K/X_S_0140_0002.h5"})
    workspace.flush_display()
    assert workspace._image_artists["Pil300K"] is first  # same artist, new data
    assert float(first.get_array().max()) == float(np.log1p(5.0))


def _cell(workspace: OnlineAnalysisWorkspace, row: int, column: int) -> str:
    return workspace.file_rows()[row].text(column)


def test_table_has_one_row_per_exposure_with_empty_and_failed_cells() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    workspace.add_curve(_payload("Pil300K", 1))
    workspace.add_curve(_payload("Eig1M", 1))
    workspace.add_curve(_payload("Pil300K", 2))
    workspace.mark_failed("Eig1M", "/data/ASWAXS/User/P5W30/Eig1M/P5W30_S_0140_0002.h5", "source file is not ready")

    assert len(workspace.file_rows()) == 2
    assert [_cell(workspace, 0, c) for c in range(3)] == ["P5W30_S_0140_0001.h5", "✓", "✓"]
    assert [_cell(workspace, 1, c) for c in range(3)] == ["P5W30_S_0140_0002.h5", "✓", "failed"]
    assert "not ready" in workspace.file_rows()[1].toolTip(2)

    workspace.add_curve(_payload("Pil300K", 3))
    assert _cell(workspace, 2, 2) == "\u2014"
    assert _plotted(workspace) == _pair(3)[:1]  # shown without its WAXS partner


def test_qc_buttons_use_only_their_detector_from_selected_rows() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    for number in (1, 2, 3):
        workspace.add_curve(_payload("Pil300K", number))
        workspace.add_curve(_payload("Eig1M", number))
    workspace.flush_display()
    workspace.select_rows([0, 2])

    saxs = [workspace.store.records[i] for i in workspace.selected_indices(("Pil300K",))]
    assert [(r.detector, r.source_path[-8:]) for r in saxs] == [("Pil300K", "_0001.h5"), ("Pil300K", "_0003.h5")]
    workspace.qc_buttons["Eig1M"].click()
    assert workspace.tabs.currentIndex() == 2
    assert workspace.selection_status.text().startswith("QC calculated from 2 ")

    workspace.plot_selected()
    assert len(workspace.curve_axis.get_lines()) == 4  # SAXS + WAXS of both rows


def _select(workspace: OnlineAnalysisWorkspace, rows) -> None:
    """What a click / Ctrl-click in the browser does."""
    workspace.curve_tree.clearSelection()
    rows_ = workspace.file_rows()
    for row in rows:
        index = workspace.curve_tree.indexFromItem(rows_[row], 0)
        workspace.curve_tree.selectionModel().select(
            index, QtCore.QItemSelectionModel.SelectionFlag.Select | QtCore.QItemSelectionModel.SelectionFlag.Rows
        )


def test_plotting_a_selection_keeps_it_while_new_frames_arrive() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    for number in (1, 2, 3):
        workspace.add_curve(_payload("Pil300K", number))
        workspace.add_curve(_payload("Eig1M", number))
    assert _plotted(workspace) == _pair(3)
    assert workspace.following  # live view moved the selection itself: still following

    _select(workspace, [0, 2])
    assert not workspace.following  # choosing rows pauses the live view
    workspace.plot_button.click()
    mine = _pair(1) [:1] + _pair(3)[:1] + _pair(1)[1:] + _pair(3)[1:]  # SAXS first, then WAXS
    assert [line.get_label() for line in workspace.curve_axis.get_lines()] == mine

    for number in (4, 5):
        workspace.add_curve(_payload("Pil300K", number))
        workspace.add_curve(_payload("Eig1M", number))
    assert _plotted(workspace) == mine  # the scan goes on, the plot stays
    assert workspace.selected_rows() == [0, 2]
    assert len(workspace.file_rows()) == 5  # new rows are still listed

    workspace.follow_button.click()  # back to the live view
    assert workspace.following
    assert _plotted(workspace) == _pair(5)
    workspace.add_curve(_payload("Pil300K", 6))
    workspace.add_curve(_payload("Eig1M", 6))
    assert _plotted(workspace) == _pair(6)


def test_double_click_plot_pauses_and_a_new_plan_resumes_following() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    for number in (1, 2):
        workspace.add_curve(_payload("Pil300K", number))
        workspace.add_curve(_payload("Eig1M", number))
    workspace.flush_display()
    workspace.curve_tree.doubleClicked.emit(workspace.curve_tree.indexFromItem(workspace.file_rows()[0], 0))
    assert not workspace.following
    assert "paused" in workspace.selection_status.text()

    workspace.clear_detector("Pil300K")
    workspace.clear_detector("Eig1M")
    assert workspace.following
    workspace.add_curve(_payload("Pil300K", 7))
    workspace.add_curve(_payload("Eig1M", 7))
    assert _plotted(workspace) == _pair(7)
