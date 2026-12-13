"""I(q) viewer: the curve list is a tree, final results first (6.8.0)."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.iq_viewer.viewer import H5IqViewerDialog, discover_iq_curves, metadata_summary

Q = np.linspace(0.01, 0.3, 30)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _asaxs_file(tmp_path: Path) -> Path:
    path = tmp_path / "task_analysis.h5"
    with h5py.File(path, "w") as handle:
        roles = handle.create_group("entry/task/sample_roles")
        roles["gc_group"], roles["air_group"], roles["empty_group"] = 1, 2, 3
        out = handle.create_group("entry/asaxs_outputs/Au")
        out.attrs["output_name"] = "Au"
        data = out.create_group("corrected_I_q_E")
        data["q"] = np.vstack([Q, Q])
        data["I"] = np.ones((2, 30))
        data["energy"] = [11.9, 11.8]
        data["xanos_calibration_factor"] = [300.0, 200.0]
        data["sample_thickness"] = [0.15, 0.15]
        metadata = out.create_group("metadata")
        metadata["sample_group"], metadata["solvent_group"] = 5, 4
        metadata["xanos_calibration_factor"] = [300.0, 200.0]
        for name in ("solvent", "empty", "air"):
            ref = out.create_group(f"references/{name}")
            ref["q"] = np.vstack([Q, Q])
            ref["I"] = np.ones((2, 30))
            ref["energy"] = [11.9, 11.8]
        steps = handle.create_group("entry/process_03_glassy_carbon_normalization/data")
        steps["q"] = np.vstack([Q, Q])
        steps["I_sample_normalized"] = np.ones((2, 30))
        steps["energy"] = [11.9, 11.8]
        for k, (group, energy) in enumerate([(g, e) for g in (1, 2, 3, 4, 5) for e in (11.9, 11.8)]):
            curve = handle.create_group(f"entry/stitched_averages/curves/task_curve_{k + 1:03d}")
            curve.attrs["group_index"] = group
            curve.attrs["energy_kev"] = energy
            curve["q"] = Q
            curve["I"] = np.ones(30)
    return path


def _open(app, path: Path) -> H5IqViewerDialog:
    dialog = H5IqViewerDialog()
    dialog.open_file(path)
    for _ in range(400):
        app.processEvents()
        if dialog.h5_load_worker is None and dialog._curve_items():
            break
        if dialog.h5_load_worker is not None:
            dialog.h5_load_worker.wait(50)
    return dialog


def _top(dialog: H5IqViewerDialog) -> list[str]:
    return [dialog.curve_list.topLevelItem(i).text(0) for i in range(dialog.curve_list.topLevelItemCount())]


def test_discovery_knows_group_energy_and_role(tmp_path: Path) -> None:
    with h5py.File(_asaxs_file(tmp_path), "r") as handle:
        stitched = [r for r in discover_iq_curves(handle) if "stitched" in r.group_path]
    assert {(r.group_index, r.group_role) for r in stitched} == {(1, "GC"), (2, "air"), (3, "empty"), (4, "solvent"), (5, "Au")}
    assert {r.energy_kev for r in stitched} == {11.9, 11.8}


def test_tree_puts_final_results_first_and_open(app, tmp_path: Path) -> None:
    dialog = _open(app, _asaxs_file(tmp_path))
    assert _top(dialog) == [
        "Final results  (2)",
        "References (solvent, empty, air)  (6)",
        "Processing steps  (2)",
        "Original data (group averages)  (10)",
    ]
    final = dialog.curve_list.topLevelItem(0)
    assert final.isExpanded() and not dialog.curve_list.topLevelItem(1).isExpanded()
    au = final.child(0)
    assert au.text(0) == "Au  (2)" and au.child(0).text(0) == "11.9000 keV  (#001)"
    # the first final curve is selected after opening
    assert [dialog.curves[i].group_path for i in dialog._selected_curve_indices()] == ["/entry/asaxs_outputs/Au/corrected_I_q_E"]
    stitched = dialog.curve_list.topLevelItem(3).child(0)
    assert [stitched.child(i).text(0) for i in range(stitched.childCount())][:3] == ["Group 1 · GC  (2)", "Group 2 · air  (2)", "Group 3 · empty  (2)"]
    dialog.close()


def test_selecting_a_heading_selects_its_curves(app, tmp_path: Path) -> None:
    dialog = _open(app, _asaxs_file(tmp_path))
    dialog.curve_list.clearSelection()
    dialog.curve_list.topLevelItem(1).child(0).setSelected(True)  # References > Au
    selected = [dialog.curves[i] for i in dialog._selected_curve_indices()]
    assert len(selected) == 6 and all("/references/" in c.group_path for c in selected)
    dialog.plot_selected()
    assert len(dialog.ax.get_lines()) == 6
    dialog.close()


def test_filter_and_expansion_survive_refill(app, tmp_path: Path) -> None:
    dialog = _open(app, _asaxs_file(tmp_path))
    dialog.curve_list.topLevelItem(1).setExpanded(True)
    dialog._refill_curve_list()
    assert dialog.curve_list.topLevelItem(1).isExpanded()
    dialog.filter_edit.setText("empty")
    texts = [dialog.curves[int(item.data(0, 256))].group_path for item in dialog._curve_items()]
    assert texts and all("empty" in t or "task_curve_00" in t for t in texts)
    dialog.close()


def test_saxs_only_stitched_curves_are_the_final_results(app, tmp_path: Path) -> None:
    path = tmp_path / "saxs_analysis.h5"
    with h5py.File(path, "w") as handle:
        for k in range(3):
            curve = handle.create_group(f"entry/stitched_averages/curves/saxs_curve_{k + 1:03d}")
            curve.attrs["group_index"] = k + 1
            curve.attrs["energy_kev"] = 8.944
            curve["q"] = Q
            curve["I"] = np.ones(30)
    dialog = _open(app, path)
    final = dialog.curve_list.topLevelItem(0)
    assert final.text(0) == "Final results  (3)"
    # one curve per group: the group heading folds into the curve row
    assert final.child(0).text(0) == "Group 1 · 8.9440 keV"
    dialog.close()


def test_metadata_summary_lists_per_energy_cf(tmp_path: Path) -> None:
    path = tmp_path / "cf_analysis.h5"
    with h5py.File(path, "w") as handle:
        handle["entry/asaxs_outputs/Au/metadata/xanos_calibration_factor"] = np.arange(1, 21) * 100.0
    with h5py.File(path, "r") as handle:
        assert "xanos_calibration_factor: [100, 200, 300," in metadata_summary(handle)
        assert "2000]" in metadata_summary(handle)


def test_right_click_shows_curve_metadata_in_merged_tab(app, tmp_path: Path) -> None:
    path = _asaxs_file(tmp_path)
    dialog = _open(app, path)
    index = next(i for i, record in enumerate(dialog.curves) if record.group_path.startswith("/entry/asaxs_outputs/Au/corrected"))
    record = dialog.curves[index]

    dialog.show_curve_metadata(record)
    app.processEvents()

    panel = dialog.metadata_panel
    assert dialog.viewer_tabs.currentWidget() is panel
    assert panel.current_path == Path(record.h5_path)
    current = panel.tree.currentItem()
    assert current.data(0, QtCore.Qt.ItemDataRole.UserRole) == record.group_path
    assert "Path: /entry/asaxs_outputs/Au/corrected_I_q_E" in panel.details_text.toPlainText()
    dialog.close()
