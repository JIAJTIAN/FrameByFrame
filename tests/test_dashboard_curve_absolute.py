"""Dashboard Final Reduced Curves: optional I × CF / thickness (6.8.0)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.app import dashboard
from aswaxs_live.app.qt import QtWidgets

Q = np.linspace(0.01, 0.3, 30)


@pytest.fixture()
def window(tmp_path, monkeypatch):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    win = dashboard.DashboardWindow()
    yield win
    win.close()


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "task_analysis.h5"
    with h5py.File(path, "w") as handle:
        data = handle.create_group("entry/asaxs_outputs/Au/corrected_I_q_E")
        data["q"] = np.vstack([Q, Q])
        data["I"] = np.vstack([np.ones(30), 2 * np.ones(30)])
        data["energy"] = [11.9, 11.8]
        data["xanos_calibration_factor"] = [300.0, 200.0]
        data["sample_thickness"] = [0.15, 0.15]
        blank = handle.create_group("entry/asaxs_outputs/Blank/corrected_I_q_E")
        blank["q"] = Q
        blank["I"] = np.ones(30)
        blank["xanos_calibration_factor"] = [np.nan]
    return path


def test_final_curves_scaled_by_cf_over_thickness(window, tmp_path: Path) -> None:
    path = _file(tmp_path)
    with h5py.File(path, "r") as handle:
        plain = window._read_final_curve_payloads(handle)
    assert [i[0] for _label, _q, i in plain] == [1.0, 2.0, 1.0]

    window.curve_absolute_check.setChecked(True)
    window._curve_factors_used = []
    with h5py.File(path, "r") as handle:
        scaled = window._read_final_curve_payloads(handle)
    assert [label for label, _q, _i in scaled] == ["Au 11.9000 keV", "Au 11.8000 keV", "Blank row 001 (no CF)"]
    assert [i[0] for _label, _q, i in scaled] == pytest.approx([300.0 / 0.15, 2 * 200.0 / 0.15, 1.0])
    assert window._curve_factors_used == [(300.0, 0.15), (200.0, 0.15)]


def test_saxs_only_curves_are_marked_without_cf(window, tmp_path: Path) -> None:
    path = tmp_path / "saxs_analysis.h5"
    with h5py.File(path, "w") as handle:
        curve = handle.create_group("entry/stitched_averages/curves/saxs_curve_001")
        curve["q"] = Q
        curve["I"] = np.ones(30)
    window.curve_absolute_check.setChecked(True)
    with h5py.File(path, "r") as handle:
        curves = window._read_final_curve_payloads(handle, include_saxs_final=True)
    assert [label for label, _q, _i in curves] == ["saxs_curve_001 (no CF)"]
