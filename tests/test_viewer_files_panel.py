"""Files list of the viewer: the I-q viewer's file tree, now for any HDF5 (6.22.0)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
import pytest

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.viewer.curves import ViewCurve
from aswaxs_live.tools.viewer.files_panel import FilesPanel
from aswaxs_live.tools.viewer.processed_file import save_processed
from test_iq_viewer_absolute_scale import _file as _cf_file
from test_iq_viewer_grouped_tree import _asaxs_file
from test_online_history import _raw
from test_viewer_files import _frames_1d

Q = np.linspace(0.01, 0.3, 20)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _write(path: Path, names: list[str], level: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for k, name in enumerate(names):
            group = handle.create_group(f"/entry/stitched_averages/curves/{name}")
            group["q"] = Q
            group["I"] = np.full(20, level + k)
            group["sigma_I"] = np.full(20, 0.1)
    return path


def _open(path: Path) -> FilesPanel:
    panel = FilesPanel()
    panel.open_file(path)
    assert panel.wait_for_loads()
    return panel


def _index(panel: FilesPanel, text: str) -> int:
    return next(i for i, curve in enumerate(panel.curves) if text in curve.label)


def _select(panel: FilesPanel, texts: list[str]) -> None:
    wanted = {_index(panel, text) for text in texts}
    panel.curve_list.clearSelection()
    for item in panel._curve_items():
        if item.data(0, QtCore.Qt.ItemDataRole.UserRole) in wanted:
            item.setSelected(True)


def _top(panel: FilesPanel) -> list[str]:
    return [panel.curve_list.topLevelItem(i).text(0) for i in range(panel.curve_list.topLevelItemCount())]


# ---- ported from test_iq_viewer_grouped_tree --------------------------------------------------


def test_tree_puts_final_results_first_and_open(app, tmp_path: Path) -> None:
    panel = _open(_asaxs_file(tmp_path))
    assert _top(panel) == [
        "Final results  (2)",
        "References (solvent, empty, air)  (6)",
        "Processing steps  (2)",
        "Original data (group averages)  (10)",
    ]
    final = panel.curve_list.topLevelItem(0)
    assert final.isExpanded() and not panel.curve_list.topLevelItem(1).isExpanded()
    au = final.child(0)
    assert au.text(0) == "Au  (2)" and au.child(0).text(0) == "11.9000 keV  (#001)"
    assert [panel.curves[i].group_path for i in panel._selected_curve_indices()] == ["/entry/asaxs_outputs/Au/corrected_I_q_E"]
    stitched = panel.curve_list.topLevelItem(3).child(0)
    assert [stitched.child(i).text(0) for i in range(stitched.childCount())][:3] == [
        "Group 1 · GC  (2)", "Group 2 · air  (2)", "Group 3 · empty  (2)"]


def test_selecting_a_heading_selects_its_curves(app, tmp_path: Path) -> None:
    panel = _open(_asaxs_file(tmp_path))
    panel.curve_list.clearSelection()
    panel.curve_list.topLevelItem(1).child(0).setSelected(True)  # References > Au
    selected = panel.selected_records()
    assert len(selected) == 6 and all("/references/" in c.group_path for c in selected)
    assert len(panel.selected_curves()) == 6


def test_filter_and_expansion_survive_refill(app, tmp_path: Path) -> None:
    panel = _open(_asaxs_file(tmp_path))
    panel.curve_list.topLevelItem(1).setExpanded(True)
    panel._refill_curve_list()
    assert panel.curve_list.topLevelItem(1).isExpanded()
    panel.filter_edit.setText("empty")
    texts = [panel.curves[int(item.data(0, 256))].group_path for item in panel._curve_items()]
    assert texts and all("empty" in t or "task_curve_00" in t for t in texts)


def test_metadata_request_carries_file_and_group(app, tmp_path: Path) -> None:
    panel = _open(_asaxs_file(tmp_path))
    record = next(r for r in panel.curves if r.group_path.startswith("/entry/asaxs_outputs/Au/corrected"))
    requests: list[tuple[str, str]] = []
    panel.metadata_requested.connect(lambda path, group: requests.append((path, group)))
    panel.request_metadata(record)
    assert requests == [(str(record.h5_path), "/entry/asaxs_outputs/Au/corrected_I_q_E")]


# ---- ported from test_iq_viewer_multi_file / test_iq_viewer_remove -----------------------------


def test_files_from_two_folders_get_prefixes(app, tmp_path: Path) -> None:
    sample_h5 = _write(tmp_path / "runA" / "film_analysis.h5", ["film"], 10.0)
    buffer_h5 = _write(tmp_path / "runB" / "air_analysis.h5", ["air"], 3.0)
    panel = _open(sample_h5)
    assert len(panel.curves) == 1 and not panel.curves[0].label.startswith("runA")
    panel.add_files([buffer_h5])
    assert panel.wait_for_loads()
    assert len(panel.curves) == 2
    assert panel.files_label.text().startswith("2 HDF5 file(s)")
    assert any(c.label.startswith("runA/film_analysis | ") for c in panel.curves)
    panel.add_files([buffer_h5])  # same file twice is ignored
    assert len(panel.curves) == 2
    panel.open_file(buffer_h5)  # Open replaces the list
    assert panel.wait_for_loads() and len(panel.curves) == 1


def _loaded(tmp_path: Path) -> tuple[FilesPanel, Path, Path]:
    a = _write(tmp_path / "runA" / "film_analysis.h5", ["film1", "film2"], 10.0)
    b = _write(tmp_path / "runB" / "air_analysis.h5", ["air1", "air2"], 3.0)
    panel = _open(a)
    panel.add_files([b])
    assert panel.wait_for_loads() and len(panel.curves) == 4
    return panel, a, b


def test_remove_curves_then_reload_brings_them_back(app, tmp_path: Path) -> None:
    panel, _a, _b = _loaded(tmp_path)
    _select(panel, ["film2", "air1"])
    panel.remove_selected_curves()
    assert len(panel.curves) == 2 and len(panel._curve_items()) == 2
    assert panel.files_label.text() == "2 HDF5 file(s), 2 curves"
    panel.reload()
    assert panel.wait_for_loads() and len(panel.curves) == 4


def test_remove_file_and_background_mark(app, tmp_path: Path) -> None:
    panel, _a, b = _loaded(tmp_path)
    panel.set_background_records([panel.curves[_index(panel, "air1")]])
    assert any(item.text(0).startswith("[BG]") for item in panel._curve_items())
    _select(panel, ["air2"])
    panel.remove_selected_files()
    assert len(panel.curves) == 2 and all("air" not in c.label for c in panel.curves)
    assert panel.files_label.text() == "1 HDF5 file(s), 2 curves"
    assert not panel.background_keys
    panel.reload()  # a removed file stays out
    assert panel.wait_for_loads() and len(panel.curves) == 2
    panel.add_files([b])  # adding it again brings it back
    assert panel.wait_for_loads() and len(panel.curves) == 4
    _select(panel, ["film1", "air1"])
    panel.remove_selected_files()
    assert panel.curves == [] and panel.files_label.text() == "No HDF5 loaded" and panel.sources == []


def test_removed_file_inside_an_added_folder(app, tmp_path: Path) -> None:
    _write(tmp_path / "data" / "s1_analysis.h5", ["s1"], 1.0)
    _write(tmp_path / "data" / "s2_analysis.h5", ["s2"], 2.0)
    panel = FilesPanel()
    panel.add_files([tmp_path / "data"])
    assert panel.wait_for_loads() and len(panel.curves) == 2
    _select(panel, ["s2"])
    panel.remove_selected_files()
    panel.reload()
    assert panel.wait_for_loads()
    assert [c.label for c in panel.curves if "s2" in c.label] == []
    panel.add_files([tmp_path / "data"])
    assert panel.wait_for_loads() and len(panel.curves) == 2


# ---- new: other file kinds and ViewCurves --------------------------------------------------------


def test_other_file_kinds_go_to_their_lists(app, tmp_path: Path) -> None:
    frames = _frames_1d(tmp_path)
    processed = tmp_path / "proc.h5"
    save_processed(processed, [ViewCurve("avg", Q, np.ones(20), None, "SAXS", "monitor")])
    raw = _raw(tmp_path, 3, 1, "Pil300K")
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w"):
        pass
    panel = FilesPanel()
    plans, curves, raws = [], [], []
    panel.plan_files_opened.connect(plans.extend)
    panel.processed_opened.connect(curves.extend)
    panel.raw_files_found.connect(raws.extend)
    panel.add_files([frames, processed, raw, empty])
    assert panel.wait_for_loads()
    assert plans == [str(frames)]
    assert [curve.label for curve in curves] == ["avg"]
    assert raws == [str(raw)]
    assert panel.curves == []
    assert "empty.h5" in panel.last_status


def test_raw_folder_lists_its_frames(app, tmp_path: Path) -> None:
    first = _raw(tmp_path, 4, 1, "Pil300K")
    second = _raw(tmp_path, 4, 1, "Eig1M")
    panel = FilesPanel()
    raws: list[str] = []
    panel.raw_files_found.connect(raws.extend)
    panel.add_files([first.parent.parent])  # Sample_A folder: Pil300K/ and Eig1M/ inside
    assert panel.wait_for_loads()
    assert sorted(raws) == sorted([str(first), str(second)])


def test_selected_curves_kind_and_scale(app, tmp_path: Path) -> None:
    panel = _open(_cf_file(tmp_path))
    by_path = {(r.group_path, r.row): r for r in panel.curves}
    corrected = panel.curve_for_record(by_path[("/entry/asaxs_outputs/Au/corrected_I_q_E", 1)])
    assert corrected.absolute_scale == pytest.approx(200.0 / 0.15)
    assert corrected.kind == "Combined" and corrected.level == "analysis" and corrected.origin == "files"
    assert corrected.energy_kev == pytest.approx(11.8)
    stitched = panel.curve_for_record(by_path[("/entry/stitched_averages/curves/curve_0001", None)])
    assert stitched.absolute_scale is None


def test_plot_label_uses_the_tree_names(app, tmp_path: Path) -> None:
    """The legend reads like the tree ("Au · 11.9000 keV  (#001)"), not the long HDF5 label."""
    panel = _open(_asaxs_file(tmp_path))
    final = next(r for r in panel.curves if r.group_path == "/entry/asaxs_outputs/Au/corrected_I_q_E")
    assert panel.curve_for_record(final).label == "Au · 11.9000 keV  (#001)"
    stitched = next(r for r in panel.curves if "stitched_averages" in r.group_path and r.group_index == 1)
    assert panel.curve_for_record(stitched).label == "Stitched group averages · Group 1 · GC · 11.9000 keV"


def test_plot_label_names_the_file_when_several_are_open(app, tmp_path: Path) -> None:
    panel, _a, _b = _loaded(tmp_path)
    labels = {panel.curve_for_record(r).label for r in panel.curves}
    assert any(label.startswith("film_analysis | ") for label in labels)
    assert any(label.startswith("air_analysis | ") for label in labels)


def _rec(label: str, h5_path: str, group: str) -> "H5CurveRecord":
    from aswaxs_live.tools.iq_viewer.viewer import H5CurveRecord

    return H5CurveRecord(label, h5_path, group, f"{group}/q", f"{group}/I", "I", None, None)


def test_asaxs_and_aswaxs_folder_names_do_not_decide_the_kind() -> None:
    """'saxs' sits inside 'asaxs' and 'waxs' inside 'aswaxs': neither is a detector."""
    from aswaxs_live.tools.viewer.files_panel import curve_kind

    eiger = _rec("Process / eig1m_x | I", "Y:/ASWAXS/Er_ASAXS/Eig1M/Er_Eig1M_analysis.h5", "/entry/process/curves/eig1m_x")
    assert curve_kind(eiger) == "WAXS"
    plain = _rec("Process / curve_0001 | I", "Y:/ASWAXS/FC_ASWAXS/run/FC_ASWAXS_analysis.h5", "/entry/process_02/curves/curve_0001")
    assert curve_kind(plain) == "Combined"
    saxs = _rec("Process / saxs_buffer | I", "Y:/data/run/run_analysis.h5", "/entry/process/curves/saxs_buffer")
    assert curve_kind(saxs) == "SAXS"


def test_raw_detector_from_the_detector_folder_not_asaxs_text() -> None:
    from aswaxs_live.tools.viewer.raw_frames import detector_for_raw

    assert detector_for_raw(Path("Y:/ASWAXS/Er_ASAXS/Eig1M/S_0001_00001.h5")) == "Eig1M"
    assert detector_for_raw(Path("Y:/ASWAXS/Er_ASWAXS/Pil300K/S_0001_00001.h5")) == "Pil300K"
    assert detector_for_raw(Path("Y:/ASWAXS/Er_ASWAXS/raw/S_0001_00001.h5")) is None
    assert detector_for_raw(Path("Y:/data/run/S_0001_eiger_00001.h5")) == "Eig1M"


def test_raw_list_uses_the_detector_resolver_for_untagged_files(app, tmp_path: Path) -> None:
    panel = FilesPanel()
    panel.raw_detector = lambda path: "Eig1M"  # the workspace gives the reducer's image-size check
    panel.add_raw_files([str(tmp_path / "run" / "S_0001_00001.h5")])
    assert panel.selected_raw_files() == [] and panel.raw_tree.topLevelItem(0).child(0).text(2) != ""


def test_file_curves_are_read_once_until_the_file_changes(app, tmp_path: Path, monkeypatch) -> None:
    import aswaxs_live.tools.viewer.files_panel as module

    path = _write(tmp_path / "run" / "film_analysis.h5", ["film"], 10.0)
    panel = _open(path)
    reads: list[str] = []
    real = module._read_curve_from_h5_path
    monkeypatch.setattr(module, "_read_curve_from_h5_path", lambda p, r: (reads.append(r.i_path), real(p, r))[1])
    record = panel.curves[0]
    first = panel.curve_for_record(record)
    assert panel.curve_for_record(record) is first and len(reads) == 1  # live redraws reuse it
    stamp = path.stat().st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(stamp, stamp))
    assert panel.curve_for_record(record) is not first and len(reads) == 2


def test_unreadable_file_curve_is_skipped_with_a_note(app, tmp_path: Path, monkeypatch) -> None:
    import aswaxs_live.tools.viewer.files_panel as module

    panel, a, _b = _loaded(tmp_path)
    real = module._read_curve_from_h5_path

    def locked(p, r):
        if Path(p) == a:
            raise OSError("unable to lock file")
        return real(p, r)

    monkeypatch.setattr(module, "_read_curve_from_h5_path", locked)
    panel.select_records(panel.curves)
    curves = panel.selected_curves()
    assert len(curves) == 2 and all(Path(c.source_path) != a for c in curves)
    assert "film_analysis" in panel.read_note and "unable to lock" in panel.read_note


def test_adding_a_rewritten_file_again_reads_it_again(app, tmp_path: Path) -> None:
    """Open-for-task after the task was re-run: the new results replace the old ones."""
    path = _write(tmp_path / "run" / "film_analysis.h5", ["film1"], 10.0)
    other = _write(tmp_path / "other" / "air_analysis.h5", ["air"], 3.0)
    panel = _open(other)
    panel.add_files([path])
    assert panel.wait_for_loads() and len(panel.curves) == 2
    stamp = path.stat().st_mtime_ns
    _write(path, ["film1", "film2"], 20.0)  # the task ran again
    os.utime(path, ns=(stamp + 2_000_000_000, stamp + 2_000_000_000))
    panel.add_files([path])
    assert panel.wait_for_loads()
    film = [c for c in panel.curves if "film" in c.label]
    assert len(film) == 2 and len(panel.curves) == 3
    assert panel.curve_for_record(film[0]).intensity[0] == pytest.approx(20.0)
