"""I(q) curves: discovery knows groups and roles; the Files tree puts final results first (6.8.0)."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.iq_viewer.viewer import discover_iq_curves, metadata_summary
from aswaxs_live.tools.viewer.files_panel import FilesPanel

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


def test_discovery_knows_group_energy_and_role(tmp_path: Path) -> None:
    with h5py.File(_asaxs_file(tmp_path), "r") as handle:
        stitched = [r for r in discover_iq_curves(handle) if "stitched" in r.group_path]
    assert {(r.group_index, r.group_role) for r in stitched} == {(1, "GC"), (2, "air"), (3, "empty"), (4, "solvent"), (5, "Au")}
    assert {r.energy_kev for r in stitched} == {11.9, 11.8}


def test_saxs_only_stitched_curves_are_the_final_results(app, tmp_path: Path) -> None:
    path = tmp_path / "saxs_analysis.h5"
    with h5py.File(path, "w") as handle:
        for k in range(3):
            curve = handle.create_group(f"entry/stitched_averages/curves/saxs_curve_{k + 1:03d}")
            curve.attrs["group_index"] = k + 1
            curve.attrs["energy_kev"] = 8.944
            curve["q"] = Q
            curve["I"] = np.ones(30)
    panel = FilesPanel()
    panel.open_file(path)
    assert panel.wait_for_loads()
    final = panel.curve_list.topLevelItem(0)
    assert final.text(0) == "Final results  (3)"
    # one curve per group: the group heading folds into the curve row
    assert final.child(0).text(0) == "Group 1 · 8.9440 keV"


def test_metadata_summary_lists_per_energy_cf(tmp_path: Path) -> None:
    path = tmp_path / "cf_analysis.h5"
    with h5py.File(path, "w") as handle:
        handle["entry/asaxs_outputs/Au/metadata/xanos_calibration_factor"] = np.arange(1, 21) * 100.0
    with h5py.File(path, "r") as handle:
        assert "xanos_calibration_factor: [100, 200, 300," in metadata_summary(handle)
        assert "2000]" in metadata_summary(handle)


