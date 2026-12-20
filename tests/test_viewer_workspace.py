"""One workspace: Live + Files + Processed, one background, average and subtract (6.22.0)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
import pytest

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace
from aswaxs_live.tools.viewer.curves import ViewCurve
from test_online_workspace_pair_plot import _pair, _payload, _plotted, _select

Q = np.geomspace(0.005, 0.3, 40)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _analysis(tmp_path: Path) -> Path:
    """A solvent reference (on the SAXS q range) and a sample in one analysis file."""
    path = tmp_path / "buffer_analysis.h5"
    with h5py.File(path, "w") as handle:
        for name, level in (("pil300k_solvent", 0.5), ("pil300k_film", 5.0)):
            group = handle.create_group(f"/entry/stitched_averages/curves/{name}")
            group["q"] = Q
            group["I"] = np.full(Q.size, level)
            group["sigma_I"] = np.full(Q.size, 0.01)
    return path


def _workspace(tmp_path: Path) -> OnlineAnalysisWorkspace:
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    workspace.files_panel.open_file(_analysis(tmp_path))
    assert workspace.files_panel.wait_for_loads()
    workspace.files_panel.clear_selection()
    return workspace


def _select_file_curve(workspace: OnlineAnalysisWorkspace, text: str) -> None:
    panel = workspace.files_panel
    panel.select_records([record for record in panel.curves if text in record.label])


def _labels(workspace: OnlineAnalysisWorkspace) -> list[str]:
    return [line.get_label() for line in workspace.curve_axis.get_lines()]


def test_three_lists_and_metadata_tab(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    assert workspace.list_splitter.count() == 3
    assert [workspace.tabs.tabText(i) for i in range(workspace.tabs.count())] == [
        "I-q Curves", "Detector Images", "Frame Stability QC", "HDF5 Metadata"]
    assert workspace.background_factor_spin.value() == pytest.approx(0.99)


def test_background_from_files_applies_to_live_follow(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _select_file_curve(workspace, "solvent")
    workspace.set_background_from_selection()
    assert "pil300k_solvent" in workspace.background_label.text()
    assert workspace.files_panel.selected_records() == []  # cleared after picking the background
    workspace.add_curve(_payload("Pil300K", 1))
    assert workspace.following
    labels = _plotted(workspace)
    assert labels == [f"{_pair(1)[0]} - 0.99 x BG"]  # the bar under the plot names the background
    workspace.clear_background()
    assert _plotted(workspace) == _pair(1)[:1]


def test_follow_keeps_files_overlay(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.add_curve(_payload("Pil300K", 1))
    _plotted(workspace)
    _select_file_curve(workspace, "film")
    workspace.plot_selected(user=True)  # plotting a Files curve does not pause the live view
    assert workspace.following
    workspace.add_curve(_payload("Pil300K", 2))
    labels = _plotted(workspace)
    assert labels[0] == _pair(2)[0]
    assert any("pil300k_film" in label for label in labels)


def test_selecting_files_does_not_pause_follow(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.add_curve(_payload("Pil300K", 1))
    _plotted(workspace)
    _select_file_curve(workspace, "film")
    assert workspace.following
    _select(workspace, [0])
    assert not workspace.following  # choosing Live rows still pauses


def test_average_live_rows_to_processed(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    for number in (1, 2, 3):
        workspace.add_curve(_payload("Pil300K", number))
        workspace.add_curve(_payload("Eig1M", number))
    _select(workspace, [0, 1, 2])
    workspace.average_selection()
    curves = workspace.processed_panel.curves
    assert sorted(curve.kind for curve in curves) == ["SAXS", "WAXS"]
    saxs = next(curve for curve in curves if curve.kind == "SAXS")
    q = np.asarray(saxs.q)
    np.testing.assert_allclose(saxs.intensity, 1.0 / q, rtol=1e-5)
    np.testing.assert_allclose(saxs.sigma, np.sqrt(3) * 0.01 / q / 3, rtol=1e-4)
    assert len(saxs.inputs) == 3
    assert workspace.processed_panel.unsaved


def test_average_refusal_is_reported(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.processed_panel.add([
        ViewCurve("a", Q, np.ones(Q.size), None, "SAXS", "monitor", 10.0),
        ViewCurve("b", Q, np.ones(Q.size), None, "SAXS", "monitor", 10.1),
    ])
    workspace.processed_panel.select_all()
    workspace.average_selection()
    assert "different energies" in workspace.selection_status.text()
    assert len(workspace.processed_panel.curves) == 2


def test_subtract_and_keep_records_inputs(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _select_file_curve(workspace, "solvent")
    workspace.set_background_from_selection()
    workspace.background_factor_spin.setValue(1.0)
    _select_file_curve(workspace, "film")
    workspace.subtract_and_keep()
    (kept,) = workspace.processed_panel.curves
    np.testing.assert_allclose(kept.intensity, 4.5)
    assert kept.background_label == "Stitched curves · pil300k_solvent" and kept.background_factor == 1.0
    assert kept.inputs and "pil300k_film" in kept.inputs[0]



def test_subtract_and_keep_skips_curves_already_subtracted(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _select_file_curve(workspace, "solvent")
    workspace.set_background_from_selection()
    workspace.background_factor_spin.setValue(1.0)
    _select_file_curve(workspace, "film")
    workspace.subtract_and_keep()
    workspace.files_panel.clear_selection()
    workspace.processed_panel.select_all()
    workspace.subtract_and_keep()  # the kept curve is selected: it must not lose the background twice
    assert len(workspace.processed_panel.curves) == 1
    assert "already" in workspace.selection_status.text()

def test_mixed_levels_status_note(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _select_file_curve(workspace, "solvent")
    workspace.set_background_from_selection()
    workspace.add_curve(_payload("Pil300K", 1))
    _plotted(workspace)
    assert "Mixed normalization" in workspace.selection_status.text()


def test_save_processed_reopens_in_files(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.processed_panel.add([ViewCurve("kept", Q, np.ones(Q.size), None, "SAXS", "monitor", 10.0)])
    target = tmp_path / "session_processed.h5"
    workspace.processed_panel.save(target)
    assert not workspace.processed_panel.unsaved
    other = OnlineAnalysisWorkspace(history_path=tmp_path / "h2.json")
    other.files_panel.add_files([target])
    assert other.files_panel.wait_for_loads()
    assert [curve.label for curve in other.processed_panel.curves] == ["kept"]


def test_processed_curves_plot_with_live(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.add_curve(_payload("Pil300K", 1))
    workspace.processed_panel.add([ViewCurve("kept", Q, np.ones(Q.size), None, "SAXS", "monitor", 10.0)])
    workspace.processed_panel.select_all()
    assert _plotted(workspace) == [_pair(1)[0], "kept"]


def test_export_writes_dat_for_every_list(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    with h5py.File(tmp_path / "buffer_analysis.h5", "a") as handle:  # the export needs every curve's energy
        handle["/entry/stitched_averages/curves/pil300k_film"].attrs["energy_kev"] = 9.7
    workspace.add_curve({**_payload("Pil300K", 1), "energy_kev": 9.6})
    _plotted(workspace)
    workspace.select_rows([0])  # the user's own Live row (Follow Latest's own pick is not exported)
    _select_file_curve(workspace, "film")
    written = workspace.export_selection(tmp_path / "out", "mixed")
    assert [path.name for path in written] == [
        "energy_001_mixed_final.dat", "energy_002_mixed_final.dat", "aswaxs_file_list.txt"]
    assert all(path.exists() for path in written)


def test_trim_still_runs_with_files_curves(app, tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.tools.online_reducer.session import OnlineCurveStore
    from test_online_history import _live_session, _run_plan

    monkeypatch.setattr(OnlineCurveStore.trim_loaded, "__defaults__", (3, frozenset()))
    engine, workspace, errors = _live_session(tmp_path, tmp_path / "history.json")
    _run_plan(engine, tmp_path, 151, 8)
    assert not errors
    workspace.files_panel.open_file(_analysis(tmp_path))
    assert workspace.files_panel.wait_for_loads()
    workspace.curve_tree.clearSelection()
    workspace.curve_tree.topLevelItem(0).setSelected(True)  # whole plan: read back from disk
    _select_file_curve(workspace, "film")
    workspace.plot_selected(user=True)
    assert len(workspace.curve_axis.get_lines()) == 16 + 1
    workspace.curve_tree.clearSelection()
    workspace.file_rows()[-1].setSelected(True)
    workspace.plot_selected(user=True)
    assert len(workspace.curve_axis.get_lines()) == 2 + 1
    assert workspace.store.loaded_count() <= 2 * 3 + 2


def test_qc_tab_reads_the_selected_analysis_file(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _select_file_curve(workspace, "film")
    workspace.tabs.setCurrentWidget(workspace.qc_widget)
    assert workspace.qc_widget.path_edit.text() == str(tmp_path / "buffer_analysis.h5")


def test_qc_tab_keeps_live_qc_until_files_selection_changes(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    for number in (1, 2, 3):
        workspace.add_curve(_payload("Pil300K", number))
    _select(workspace, [0, 1, 2])
    workspace.run_qc("Pil300K")
    workspace.tabs.setCurrentIndex(0)
    workspace.tabs.setCurrentWidget(workspace.qc_widget)
    assert workspace.qc_widget.path_edit.text() != str(tmp_path / "buffer_analysis.h5")  # live QC stays
    _select_file_curve(workspace, "film")
    workspace.tabs.setCurrentIndex(0)
    workspace.tabs.setCurrentWidget(workspace.qc_widget)
    assert workspace.qc_widget.path_edit.text() == str(tmp_path / "buffer_analysis.h5")


def test_follow_selection_is_not_an_action_selection(app, tmp_path: Path) -> None:
    """A live frame arrives first (Follow Latest selects it), then the user picks a Files background."""
    workspace = _workspace(tmp_path)
    workspace.add_curve(_payload("Pil300K", 1))
    workspace.flush_display()
    assert workspace.following and workspace.curve_tree.selectedItems()
    _select_file_curve(workspace, "solvent")
    workspace.set_background_from_selection()
    assert list(workspace.backgrounds.slots) == ["Combined"]
    assert "pil300k_solvent" in workspace.backgrounds.slots["Combined"].label
    workspace.add_curve(_payload("Pil300K", 2))
    workspace.flush_display()
    _select_file_curve(workspace, "film")
    curves = workspace.selected_view_curves()
    assert [curve.origin for curve in curves] == ["files"]  # Average / Export see only what the user chose


def test_follow_selection_alone_is_still_usable(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.add_curve(_payload("Pil300K", 1))
    workspace.flush_display()
    assert [curve.origin for curve in workspace.selected_view_curves()] == ["live"]


def test_locked_files_curve_does_not_freeze_the_plot(app, tmp_path: Path, monkeypatch) -> None:
    import aswaxs_live.tools.viewer.files_panel as module

    workspace = _workspace(tmp_path)
    workspace.add_curve(_payload("Pil300K", 1))
    workspace.flush_display()
    monkeypatch.setattr(module, "_read_curve_from_h5_path", lambda p, r: (_ for _ in ()).throw(OSError("unable to lock file")))
    _select_file_curve(workspace, "film")
    workspace.add_curve(_payload("Pil300K", 2))
    workspace.flush_display()
    assert _labels(workspace) == [_pair(2)[0]]  # the live frame is still drawn
    assert "unable to lock file" in workspace.selection_status.text()
