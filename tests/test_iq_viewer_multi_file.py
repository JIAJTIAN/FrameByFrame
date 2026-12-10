"""I-q viewer: curves from several HDF5 files in one list (6.2.7)."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.iq_viewer.viewer import H5IqViewerDialog


def _write(path: Path, name: str, level: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        group = handle.create_group(f"/entry/stitched_averages/curves/{name}")
        group["q"] = np.linspace(0.01, 0.3, 20)
        group["I"] = np.full(20, level)
        group["sigma_I"] = np.full(20, 0.1)
    return path


def _wait(dialog: H5IqViewerDialog, app: QtWidgets.QApplication) -> None:
    deadline = time.time() + 20
    while dialog.h5_load_worker is not None and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert dialog.h5_load_worker is None


def _index(dialog: H5IqViewerDialog, text: str) -> int:
    return next(i for i, curve in enumerate(dialog.curves) if text in curve.label)


def test_background_from_another_file(tmp_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    sample_h5 = _write(tmp_path / "runA" / "film_analysis.h5", "film", 10.0)
    buffer_h5 = _write(tmp_path / "runB" / "air_analysis.h5", "air", 3.0)

    dialog = H5IqViewerDialog()
    dialog.open_file(sample_h5)
    _wait(dialog, app)
    assert len(dialog.curves) == 1 and not dialog.curves[0].label.startswith("runA")  # one file: no file prefix

    dialog.add_files([buffer_h5])
    _wait(dialog, app)
    assert len(dialog.curves) == 2
    assert dialog.files_label.text().startswith("2 HDF5 file(s)")
    assert any(c.label.startswith("runA/film_analysis | ") for c in dialog.curves)
    assert any(c.label.startswith("runB/air_analysis | ") for c in dialog.curves)

    dialog.add_files([buffer_h5])  # same file twice is ignored
    assert len(dialog.curves) == 2

    sample, background = _index(dialog, "film"), _index(dialog, "air")
    dialog._set_background_from_record_index(background)
    dialog.background_factor_spin.setValue(1.0)
    q, intensity, _sigma, label, _record = dialog._prepared_curve_data(sample, sample_h5, dialog._background_curve_data())
    np.testing.assert_allclose(intensity, 7.0)

    dialog.clear_background()
    dialog._append_pair_row(sample, background)
    (payload,) = dialog._pair_curve_payloads()
    np.testing.assert_allclose(payload[2], 7.0)

    # Reload re-reads both files and keeps the pair pointing at the same curves.
    dialog.load_file()
    _wait(dialog, app)
    assert len(dialog.curves) == 2 and dialog.pair_table.rowCount() == 1
    (payload,) = dialog._pair_curve_payloads()
    np.testing.assert_allclose(payload[2], 7.0)

    # Open replaces the list (and its pairs) with one file again.
    dialog.open_file(buffer_h5)
    _wait(dialog, app)
    assert len(dialog.curves) == 1 and dialog.pair_table.rowCount() == 0
    dialog.close()
