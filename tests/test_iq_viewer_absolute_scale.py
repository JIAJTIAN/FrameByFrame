"""I(q) viewer: optional I × CF / thickness, from the CF stored for each curve."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.iq_viewer.viewer import curve_cf_thickness, discover_iq_curves
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace

Q = np.linspace(0.01, 0.3, 30)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "task_analysis.h5"
    with h5py.File(path, "w") as handle:
        data = handle.create_group("entry/asaxs_outputs/Au/corrected_I_q_E")
        data.create_dataset("q", data=np.vstack([Q, Q]))
        data.create_dataset("I", data=np.vstack([np.ones(30), 2 * np.ones(30)]))
        data.create_dataset("sigma_I", data=0.1 * np.ones((2, 30)))
        data.create_dataset("energy", data=[11.9, 11.8])
        data.create_dataset("xanos_calibration_factor", data=[300.0, 200.0])
        data.create_dataset("sample_thickness", data=[0.15, 0.15])
        solvent = handle.create_group("entry/asaxs_outputs/Au/references/solvent")
        solvent.create_dataset("q", data=np.vstack([Q, Q]))
        solvent.create_dataset("I", data=np.vstack([np.ones(30), np.ones(30)]))
        solvent.create_dataset("xanos_calibration_factor", data=[300.0, 200.0])
        solvent.create_dataset("sample_thickness", data=[0.15, 0.15])
        nocf = handle.create_group("entry/asaxs_outputs/Blank/corrected_I_q_E")  # no GC group: CF is NaN
        nocf.create_dataset("q", data=Q)
        nocf.create_dataset("I", data=np.ones(30))
        nocf.create_dataset("xanos_calibration_factor", data=[np.nan])
        stitched = handle.create_group("entry/stitched_averages/curves/curve_0001")
        stitched.create_dataset("q", data=Q)
        stitched.create_dataset("I", data=np.ones(30))
    return path


def _records(path: Path):
    with h5py.File(path, "r") as handle:
        return {(r.group_path, r.row): r for r in discover_iq_curves(handle, source_path=path)}, path


def test_cf_and_thickness_come_from_the_curve_row(tmp_path: Path) -> None:
    records, path = _records(_file(tmp_path))
    with h5py.File(path, "r") as handle:
        assert curve_cf_thickness(handle, records[("/entry/asaxs_outputs/Au/corrected_I_q_E", 1)]) == (200.0, 0.15)
        assert curve_cf_thickness(handle, records[("/entry/asaxs_outputs/Au/references/solvent", 0)]) == (300.0, 0.15)
        assert curve_cf_thickness(handle, records[("/entry/asaxs_outputs/Blank/corrected_I_q_E", None)]) is None
        assert curve_cf_thickness(handle, records[("/entry/stitched_averages/curves/curve_0001", None)]) is None


def test_ticking_the_box_replots_in_absolute_units(app, tmp_path: Path) -> None:
    path = _file(tmp_path)
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    panel = workspace.files_panel
    panel.open_file(path)
    assert panel.wait_for_loads()
    wanted = {("/entry/asaxs_outputs/Au/corrected_I_q_E", 1), ("/entry/stitched_averages/curves/curve_0001", None)}
    panel.select_records([record for record in panel.curves if (record.group_path, record.row) in wanted])
    workspace.plot_selected(user=True)
    before = {line.get_label(): line.get_ydata()[0] for line in workspace.curve_axis.get_lines()}
    assert sorted(before.values()) == [1.0, 2.0]

    workspace.absolute_check.setChecked(True)  # replots by itself
    after = {line.get_label(): line.get_ydata()[0] for line in workspace.curve_axis.get_lines()}
    assert sorted(after.values()) == pytest.approx([1.0, 2.0 * 200.0 / 0.15])
    assert any(label.endswith("(no CF)") for label in after)
    assert "1 without a CF" in workspace.selection_status.text()
