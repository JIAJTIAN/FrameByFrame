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
from aswaxs_live.tools.iq_viewer.viewer import H5IqViewerDialog, _read_curve_from_h5_path, discover_iq_curves

from test_asaxs_reference_curves import SAMPLE, SOLVENT, Q, _combined, _settings


@pytest.fixture
def viewer(tmp_path: Path):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    path = _combined(tmp_path)
    assert write_stitched_asaxs_outputs(path, _settings((f"Au:{SAMPLE}:{SOLVENT}",)))
    with h5py.File(path, "r") as handle:
        records = [replace(record, h5_path=str(path)) for record in discover_iq_curves(handle)]
    dialog = H5IqViewerDialog()
    dialog.path_edit.setText(str(path))
    dialog._h5_load_complete(path, records, [path])
    yield dialog
    dialog.close()


def _index(dialog: H5IqViewerDialog, part: str, group: int | None = None) -> int:
    return next(
        index for index, curve in enumerate(dialog.curves)
        if part in curve.group_path and (group is None or curve.group_index == group) and curve.row in (None, 0, 1)
    )


def _plot(dialog: H5IqViewerDialog, sample: int, background: int, factor: float) -> None:
    dialog._set_background_from_record_index(background)
    dialog.background_factor_spin.setValue(factor)
    dialog.curve_list.clearSelection()
    dialog._select_curve_indices([sample])
    dialog.plot_selected()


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
    assert f"{negative.sum()} point(s) <= 0 after subtraction" in viewer.status_label.text()
    assert "already has its background subtracted" not in viewer.status_label.text()  # group averages: fine


def test_whole_range_plots_without_a_note_when_the_background_is_smaller(viewer) -> None:
    _plot(viewer, _index(viewer, "stitched_averages", SAMPLE), _index(viewer, "stitched_averages", SOLVENT), 0.99)
    lines = viewer.ax.get_lines()
    assert len(lines) == 1 and np.isclose(np.max(lines[0].get_xdata()), Q.max())
    assert "<= 0" not in viewer.status_label.text()


def test_subtracting_from_a_final_result_says_its_background_is_already_removed(viewer) -> None:
    final = _index(viewer, "/entry/asaxs_outputs/Au/corrected_I_q_E")
    reference = _index(viewer, "/entry/asaxs_outputs/Au/references/")
    _plot(viewer, final, reference, 0.99)
    assert "already has its background subtracted" in viewer.status_label.text()

    viewer._append_pair_row(final, reference)  # the pair table warns the same way
    viewer.plot_pair_outputs()
    assert "already has its background subtracted" in viewer.status_label.text()


def test_plots_without_a_background_are_unchanged(viewer) -> None:
    viewer.clear_background()
    viewer.curve_list.clearSelection()
    viewer._select_curve_indices([_index(viewer, "/entry/asaxs_outputs/Au/corrected_I_q_E")])
    viewer.plot_selected()
    assert all(line.get_marker() != "o" for line in viewer.ax.get_lines())
    assert "<= 0" not in viewer.status_label.text() and "already has" not in viewer.status_label.text()
