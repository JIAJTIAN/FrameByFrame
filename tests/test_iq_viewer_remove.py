"""I-q viewer: remove curves or whole files from the left list (6.2.10)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.iq_viewer.viewer import H5IqViewerDialog

from test_iq_viewer_multi_file import _index, _wait


def _write(path: Path, names: list[str], level: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for k, name in enumerate(names):
            group = handle.create_group(f"/entry/stitched_averages/curves/{name}")
            group["q"] = np.linspace(0.01, 0.3, 20)
            group["I"] = np.full(20, level + k)
            group["sigma_I"] = np.full(20, 0.1)
    return path


def _select(dialog: H5IqViewerDialog, texts: list[str]) -> None:
    wanted = {_index(dialog, text) for text in texts}
    dialog.curve_list.clearSelection()
    for row in range(dialog.curve_list.count()):
        item = dialog.curve_list.item(row)
        if item.data(QtCore.Qt.ItemDataRole.UserRole) in wanted:
            item.setSelected(True)


def _labels(dialog: H5IqViewerDialog) -> list[str]:
    return [dialog.curve_list.item(row).text() for row in range(dialog.curve_list.count())]


def _loaded(tmp_path: Path, app) -> tuple[H5IqViewerDialog, Path, Path]:
    a = _write(tmp_path / "runA" / "film_analysis.h5", ["film1", "film2"], 10.0)
    b = _write(tmp_path / "runB" / "air_analysis.h5", ["air1", "air2"], 3.0)
    dialog = H5IqViewerDialog()
    dialog.open_file(a)
    _wait(dialog, app)
    dialog.add_files([b])
    _wait(dialog, app)
    assert len(dialog.curves) == 4
    return dialog, a, b


def test_remove_curves_then_reload_brings_them_back(tmp_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, _a, _b = _loaded(tmp_path, app)
    _select(dialog, ["film2", "air1"])
    dialog.remove_selected_curves()
    assert len(dialog.curves) == 2 and dialog.curve_list.count() == 2
    assert not any("film2" in text or "air1" in text for text in _labels(dialog))
    assert dialog.files_label.text() == "2 HDF5 file(s), 2 curves"

    dialog.load_file()  # Reload
    _wait(dialog, app)
    assert len(dialog.curves) == 4
    dialog.close()


def test_remove_file_drops_its_curves_pairs_and_background(tmp_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog, a, b = _loaded(tmp_path, app)
    dialog._append_pair_row(_index(dialog, "film2"), _index(dialog, "film1"))  # survives: both in file A
    dialog._set_background_from_record_index(_index(dialog, "air1"))
    _select(dialog, ["film1"])
    dialog.add_pair_from_selection()  # film1 - air1
    assert dialog.pair_table.rowCount() == 2

    _select(dialog, ["air2"])
    dialog.remove_selected_files()
    assert len(dialog.curves) == 2 and all("air" not in c.label for c in dialog.curves)
    assert dialog.files_label.text() == "1 HDF5 file(s), 2 curves"
    assert dialog.pair_table.rowCount() == 1
    sample = dialog.pair_table.item(0, 1).data(QtCore.Qt.ItemDataRole.UserRole)
    assert "film2" in dialog.curves[int(sample)].label
    assert dialog.background_curve is None

    dialog.load_file()  # Reload keeps a removed file out
    _wait(dialog, app)
    assert len(dialog.curves) == 2

    dialog.add_files([b])  # adding it again brings it back
    _wait(dialog, app)
    assert len(dialog.curves) == 4

    _select(dialog, ["film1", "air1"])
    dialog.remove_selected_files()  # everything gone: empty viewer
    assert dialog.curves == [] and dialog.files_label.text() == "No HDF5 loaded"
    assert dialog.sources == [] and dialog.path_edit.text() == ""
    dialog.close()


def test_removed_file_inside_an_added_folder(tmp_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _write(tmp_path / "data" / "s1_analysis.h5", ["s1"], 1.0)
    _write(tmp_path / "data" / "s2_analysis.h5", ["s2"], 2.0)
    dialog = H5IqViewerDialog()
    dialog.add_files([tmp_path / "data"])
    _wait(dialog, app)
    assert len(dialog.curves) == 2
    _select(dialog, ["s2"])
    dialog.remove_selected_files()
    dialog.load_file()
    _wait(dialog, app)
    assert [c.label for c in dialog.curves if "s2" in c.label] == []  # folder re-read, file stays out
    dialog.add_files([tmp_path / "data"])  # adding the folder again restores it
    _wait(dialog, app)
    assert len(dialog.curves) == 2
    dialog.close()
