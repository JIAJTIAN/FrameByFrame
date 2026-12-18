"""6.21.4: a background subtraction that goes <= 0 is reported and drawn, not silently cut off the log plot."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from aswaxs_live.app.qt import QtWidgets  # first: selects PySide6

import h5py
import numpy as np
import pytest

from aswaxs_live.reduction.stitching import write_stitched_asaxs_outputs
from aswaxs_live.tools.iq_viewer.viewer import _read_curve_from_h5_path
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace

from test_asaxs_reference_curves import SAMPLE, SOLVENT, Q, _combined, _settings


class _Viewer:
    """The viewer workspace with one analysis file under Files."""

    def __init__(self, tmp_path: Path) -> None:
        path = _combined(tmp_path)
        assert write_stitched_asaxs_outputs(path, _settings((f"Au:{SAMPLE}:{SOLVENT}",)))
        self.workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
        self.panel = self.workspace.files_panel
        self.panel.open_file(path)
        assert self.panel.wait_for_loads()
        self.curves = self.panel.curves
        self.ax = self.workspace.curve_axis

    def status(self) -> str:
        return self.workspace.selection_status.text()


@pytest.fixture
def viewer(tmp_path: Path):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _Viewer(tmp_path)


def _index(viewer: _Viewer, part: str, group: int | None = None) -> int:
    return next(
        index for index, curve in enumerate(viewer.curves)
        if part in curve.group_path and (group is None or curve.group_index == group) and curve.row in (None, 0, 1)
    )


def _plot(viewer: _Viewer, sample: int, background: int, factor: float) -> None:
    viewer.panel.select_records([viewer.curves[background]])
    viewer.workspace.set_background_from_selection()
    viewer.workspace.background_factor_spin.setValue(factor)
    viewer.panel.select_records([viewer.curves[sample]])
    viewer.workspace.plot_selected(user=True)


def test_negative_stretch_is_drawn_as_hollow_markers_and_reported(viewer) -> None:
    sample = _index(viewer, "stitched_averages", SAMPLE)
    solvent = _index(viewer, "stitched_averages", SOLVENT)
    factor = 2.3  # sample - 2.3 x solvent goes negative part-way along q
    path = Path(viewer.curves[sample].h5_path)
    _q, sample_i, _s = _read_curve_from_h5_path(path, viewer.curves[sample])
    _q, solvent_i, _s = _read_curve_from_h5_path(path, viewer.curves[solvent])
    negative = sample_i - factor * solvent_i < 0
    assert 0 < negative.sum() < negative.size  # the test needs a crossover inside the q range
    _plot(viewer, sample, solvent, factor)

    lines = viewer.ax.get_lines()
    curve = [line for line in lines if line.get_marker() in ("None", None, "")]
    markers = [line for line in lines if line.get_marker() == "o"]
    assert len(curve) == 1 and np.allclose(curve[0].get_xdata(), Q[~negative])
    assert len(markers) == 1 and markers[0].get_label().startswith("_")  # not in the legend
    assert np.allclose(markers[0].get_xdata(), Q[negative])
    assert np.allclose(markers[0].get_ydata(), np.abs(sample_i - factor * solvent_i)[negative])  # |I|
    assert f"{negative.sum()} point(s) <= 0 after subtraction" in viewer.status()
    assert "already has its background subtracted" not in viewer.status()  # group averages: fine


def test_whole_range_plots_without_a_note_when_the_background_is_smaller(viewer) -> None:
    _plot(viewer, _index(viewer, "stitched_averages", SAMPLE), _index(viewer, "stitched_averages", SOLVENT), 0.99)
    lines = viewer.ax.get_lines()
    assert len(lines) == 1 and np.isclose(np.max(lines[0].get_xdata()), Q.max())
    assert "<= 0" not in viewer.status()


def test_subtracting_from_a_final_result_says_its_background_is_already_removed(viewer) -> None:
    final = _index(viewer, "/entry/asaxs_outputs/Au/corrected_I_q_E")
    reference = _index(viewer, "/entry/asaxs_outputs/Au/references/")
    _plot(viewer, final, reference, 0.99)
    assert "already has its background subtracted" in viewer.status()


def test_plots_without_a_background_are_unchanged(viewer) -> None:
    viewer.workspace.clear_background()
    viewer.panel.select_records([viewer.curves[_index(viewer, "/entry/asaxs_outputs/Au/corrected_I_q_E")]])
    viewer.workspace.plot_selected(user=True)
    assert all(line.get_marker() != "o" for line in viewer.ax.get_lines())
    assert "<= 0" not in viewer.status() and "already has" not in viewer.status()
