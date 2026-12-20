"""Viewer "Export ASWAXS format…": a numbered series sorted by energy, unscaled I, every curve's energy (6.27.0)."""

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
from aswaxs_live.tools.viewer.export import (
    ExportRefused,
    curve_energy,
    default_export_name,
    export_aswaxs_series,
    same_energy_groups,
)

Q = np.geomspace(0.005, 0.3, 40)
ENERGIES = (11.95, 11.90, 11.92)  # stored out of order: the export sorts them
CF = (250.0, 260.0, 270.0)
THICKNESS = 0.15


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _header(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") and "=" in line:
            key, value = line[1:].split("=", 1)
            values[key] = value
    return values


def _analysis(tmp_path: Path) -> Path:
    path = tmp_path / "Au_task_analysis.h5"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("/entry/asaxs_outputs/Au_NP/corrected_I_q_E")
        group["q"] = Q
        group["I"] = np.vstack([np.full(Q.size, 1.0 + row) for row in range(3)])
        group["sigma_I"] = np.full((3, Q.size), 0.01)
        group["energy"] = np.asarray(ENERGIES)
        group["xanos_calibration_factor"] = np.asarray(CF)
        group["sample_thickness"] = np.full(3, THICKNESS)
        solvent = handle.create_group("/entry/stitched_averages/curves/pil300k_solvent")
        solvent["q"] = Q
        solvent["I"] = np.full(Q.size, 0.5)
        solvent["sigma_I"] = np.full(Q.size, 0.01)
        solvent.attrs["energy_kev"] = 11.90
    return path


def _raw(tmp_path: Path, name: str, energy: float | None) -> Path:
    path = tmp_path / "raw" / "Pil300K" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        attrs = handle.create_group("entry/instrument/NDAttributes")
        if energy is not None:
            attrs["Mono_Energy"] = np.asarray([energy])
    return path


def _curve(label: str, energy: float | None, source: str = "", level: float = 1.0) -> ViewCurve:
    return ViewCurve(label, Q, np.full(Q.size, level), np.full(Q.size, 0.01), "SAXS", "monitor", energy,
                     origin="processed", source_path=source)


def _workspace(tmp_path: Path) -> OnlineAnalysisWorkspace:
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    workspace.files_panel.open_file(_analysis(tmp_path))
    assert workspace.files_panel.wait_for_loads()
    workspace.files_panel.clear_selection()
    return workspace


def _select_final(workspace: OnlineAnalysisWorkspace) -> None:
    panel = workspace.files_panel
    panel.select_records([record for record in panel.curves if record.i_path.endswith("/Au_NP/corrected_I_q_E/I")])


# ---- the pure export ---------------------------------------------------------------------------


def test_series_is_numbered_by_ascending_energy_with_a_file_list(tmp_path: Path) -> None:
    curves = [_curve("c", 11.95, level=3), _curve("a", 11.90, level=1), _curve("b", 11.92, level=2)]
    written = export_aswaxs_series(tmp_path, "Au NP", curves)
    names = [path.name for path in written]
    assert names == ["energy_001_Au_NP_final.dat", "energy_002_Au_NP_final.dat", "energy_003_Au_NP_final.dat",
                     "aswaxs_file_list.txt"]
    listed = (tmp_path / "aswaxs_file_list.txt").read_text(encoding="utf-8").splitlines()
    assert [Path(item).name for item in listed] == names[:3]
    for path, energy, level in zip(written, (11.90, 11.92, 11.95), (1, 2, 3)):
        header = _header(path)
        assert float(header["Energy"]) == pytest.approx(energy)
        for key in ("CF", "Thickness", "xrf_bkg", "metadata_json", "col_names", "columns"):
            assert key in header
        assert np.allclose(np.loadtxt(path)[:, 1], level)


def test_missing_energy_is_read_again_from_the_raw_file(tmp_path: Path) -> None:
    raw = _raw(tmp_path, "film_S_0001_0001.h5", 9.659)
    assert curve_energy(_curve("film", None, str(raw))) == pytest.approx(9.659)


def test_no_energy_anywhere_refuses_and_names_the_curve(tmp_path: Path) -> None:
    raw = _raw(tmp_path, "film_S_0001_0001.h5", None)
    curves = [_curve("good", 9.6), _curve("no energy here", None, str(raw))]
    with pytest.raises(ExportRefused, match="no energy here"):
        export_aswaxs_series(tmp_path / "out", "film", curves)
    assert not (tmp_path / "out").exists()


def test_same_energy_groups_within_half_an_ev() -> None:
    curves = [_curve("saxs", 9.6590), _curve("other", 9.7), _curve("waxs", 9.6594)]
    assert same_energy_groups(curves) == [[0, 2]]
    assert same_energy_groups([_curve("a", 9.659), _curve("b", 9.6600)]) == []  # 1 eV apart


def test_ties_keep_list_order_and_unique_numbers(tmp_path: Path) -> None:
    curves = [_curve("saxs", 9.659, level=1), _curve("waxs", 9.659, level=2), _curve("low", 9.5, level=3)]
    written = export_aswaxs_series(tmp_path, "film", curves)
    assert [np.loadtxt(path)[0, 1] for path in written[:3]] == [3, 1, 2]
    assert len({path.name for path in written}) == 4


def test_default_name_from_the_selection(tmp_path: Path) -> None:
    assert default_export_name([_curve("a", 9.6, str(tmp_path / "AuNP_S_0012_0001.h5")),
                                _curve("b", 9.7, str(tmp_path / "AuNP_S_0012_0002.h5"))]) == "AuNP"
    assert default_export_name([_curve("a", 9.6, str(tmp_path / "film_1_analysis.h5")),
                                _curve("b", 9.7, str(tmp_path / "film_2_analysis.h5"))]) == "film"
    assert default_export_name([_curve("a", 9.6)]) == "curves"


# ---- the viewer -------------------------------------------------------------------------------


def test_button_text(app, tmp_path: Path) -> None:
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    assert workspace.export_button.text() == "Export ASWAXS format…"


def test_final_result_exports_unscaled_with_cf_and_absolute_tick_changes_nothing(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _select_final(workspace)
    assert workspace.default_export_name() == "Au_NP"
    plain = workspace.export_selection(tmp_path / "plain", "Au_NP")
    workspace.absolute_check.setChecked(True)
    _select_final(workspace)
    scaled = workspace.export_selection(tmp_path / "abs", "Au_NP")
    assert "unscaled" in workspace.selection_status.text() and "CF" in workspace.selection_status.text()
    assert [path.name for path in plain] == [path.name for path in scaled] == [
        "energy_001_Au_NP_final.dat", "energy_002_Au_NP_final.dat", "energy_003_Au_NP_final.dat",
        "aswaxs_file_list.txt"]
    for first, second in zip(plain[:3], scaled[:3]):
        assert first.read_bytes() == second.read_bytes()
    # Ascending energy; I as stored (row 1 is 11.90 keV, I = 2), CF and thickness of that row in the header.
    header = _header(plain[0])
    assert float(header["Energy"]) == pytest.approx(11.90)
    assert float(header["CF"]) == pytest.approx(260.0)
    assert float(header["Thickness"]) == pytest.approx(THICKNESS)
    assert np.allclose(np.loadtxt(plain[0])[:, 1], 2.0)


def test_subtracted_and_averaged_curves_keep_their_energy(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    panel = workspace.files_panel
    panel.select_records([record for record in panel.curves if "pil300k_solvent" in record.i_path])
    workspace.set_background_from_selection()
    workspace.background_factor_spin.setValue(1.0)
    _select_final(workspace)
    workspace.subtract_and_keep()
    kept = workspace.processed_panel.curves
    assert sorted(curve.energy_kev for curve in kept) == pytest.approx(sorted(ENERGIES))
    workspace.processed_panel.clear_selection()
    workspace.files_panel.clear_selection()
    workspace.clear_background()
    workspace.processed_panel.select_all()
    written = workspace.export_selection(tmp_path / "kept", "Au_NP_sub")
    assert len(written) == 4
    assert float(_header(written[0])["Energy"]) == pytest.approx(11.90)
    assert np.allclose(np.loadtxt(written[0])[:, 1], 1.5)  # 2 - 1 x 0.5: the subtraction stays applied

    two = [_curve("x", 9.6590), _curve("y", 9.6592)]
    workspace.processed_panel.add(two)
    workspace.files_panel.clear_selection()
    _select_processed(workspace, ["x", "y"])
    workspace.average_selection()
    averaged = workspace.processed_panel.curves[-1]
    assert averaged.energy_kev == pytest.approx(9.6591)


def _select_processed(workspace: OnlineAnalysisWorkspace, labels: list[str]) -> None:
    from aswaxs_live.tools.viewer.processed_panel import INDEX_ROLE

    tree = workspace.processed_panel.tree
    for row in range(tree.topLevelItemCount()):
        item = tree.topLevelItem(row)
        item.setSelected(workspace.processed_panel.curves[int(item.data(0, INDEX_ROLE))].label in labels)


def test_missing_energy_refuses_in_the_viewer(app, tmp_path: Path) -> None:
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    workspace.processed_panel.add([_curve("has energy", 9.6), _curve("lost energy", None)])
    workspace.processed_panel.select_all()
    assert workspace.export_selection(tmp_path / "out", "film") == []
    assert "lost energy" in workspace.selection_status.text()
    assert not (tmp_path / "out").exists()


def test_same_energy_warns_and_can_be_cancelled(app, tmp_path: Path, monkeypatch) -> None:
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    workspace.processed_panel.add([_curve("SAXS curve", 9.659), _curve("WAXS curve", 9.6592), _curve("low", 9.5)])
    asked: list[str] = []

    def answer(value):
        def ask(text: str) -> bool:
            asked.append(text)
            return value
        return ask

    monkeypatch.setattr(workspace, "_confirm_same_energy", answer(False))
    workspace.processed_panel.select_all()
    assert workspace.export_selection(tmp_path / "out", "film") == []
    assert "SAXS curve" in asked[0] and "WAXS curve" in asked[0] and "low" not in asked[0]
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(workspace, "_confirm_same_energy", answer(True))
    workspace.processed_panel.select_all()
    written = workspace.export_selection(tmp_path / "out", "film")
    assert [path.name for path in written][:3] == [f"energy_00{n}_film_final.dat" for n in (1, 2, 3)]


def test_existing_series_is_only_overwritten_when_confirmed(app, tmp_path: Path, monkeypatch) -> None:
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    workspace.processed_panel.add([_curve("a", 9.6, level=1)])
    workspace.processed_panel.select_all()
    first = workspace.export_selection(tmp_path / "out", "film")
    monkeypatch.setattr(workspace, "_confirm_overwrite", lambda text: False)
    workspace.processed_panel.select_all()
    assert workspace.export_selection(tmp_path / "out", "film") == []
    monkeypatch.setattr(workspace, "_confirm_overwrite", lambda text: True)
    workspace.processed_panel.select_all()
    assert workspace.export_selection(tmp_path / "out", "film") == first


def test_live_curve_energy_read_from_its_raw_file(app, tmp_path: Path) -> None:
    from test_online_workspace_pair_plot import _payload

    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    payload = _payload("Pil300K", 1)
    payload["source_path"] = str(_raw(tmp_path, "P5W30_S_0140_0001.h5", 9.659))
    workspace.add_curve(payload)  # the payload carries no energy
    workspace.flush_display()
    workspace.select_rows([0])
    written = workspace.export_selection(tmp_path / "out", "P5W30")
    assert float(_header(written[0])["Energy"]) == pytest.approx(9.659)


# ---- averages keep the CF, thickness and xrf_bkg of their inputs ---------------------------------


def _header_curve(label: str, cf: float | None, thickness: float | None = THICKNESS, xrf: float | None = 0.0) -> ViewCurve:
    return ViewCurve(label, Q, np.full(Q.size, 2.0), np.full(Q.size, 0.01), "SAXS", "analysis", 11.90,
                     origin="files", cf=cf, thickness=thickness, xrf_bkg=xrf,
                     absolute_scale=None if cf is None else cf / thickness)


def test_average_keeps_a_shared_cf_and_thickness() -> None:
    from aswaxs_live.tools.viewer.curves import average

    (result,) = average([_header_curve("a", 260.0), _header_curve("b", 260.0)])
    assert result.cf == pytest.approx(260.0)
    assert result.thickness == pytest.approx(THICKNESS)
    assert result.xrf_bkg == pytest.approx(0.0)
    assert result.absolute_scale == pytest.approx(260.0 / THICKNESS)


def test_average_of_different_cfs_has_no_cf() -> None:
    from aswaxs_live.tools.viewer.curves import average, header_note

    curves = [_header_curve("a", 260.0), _header_curve("b", 270.0)]
    (result,) = average(curves)
    assert result.cf is None and result.thickness is None and result.absolute_scale is None
    assert "CF" in header_note(curves)
    assert header_note([_header_curve("a", 260.0), _header_curve("b", 260.0)]) == ""


def test_averaged_final_curves_export_with_their_cf(app, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    panel = workspace.files_panel
    final = [record for record in panel.curves if record.i_path.endswith("/Au_NP/corrected_I_q_E/I")]
    row_1190 = [record for record in final if abs(record.energy_kev - 11.90) < 1e-6]
    assert len(row_1190) == 1
    panel.select_records(row_1190 * 1)
    workspace.average_selection()  # an average of one curve still goes through average()
    averaged = workspace.processed_panel.curves[-1]
    assert averaged.cf == pytest.approx(CF[ENERGIES.index(11.90)])
    workspace.files_panel.clear_selection()
    _select_processed(workspace, [averaged.label])
    written = workspace.export_selection(tmp_path / "avg", "Au_NP_avg")
    header = _header(written[0])
    assert float(header["CF"]) == pytest.approx(CF[ENERGIES.index(11.90)])
    assert float(header["Thickness"]) == pytest.approx(THICKNESS)


def test_saved_processed_curves_keep_their_cf(tmp_path: Path) -> None:
    from aswaxs_live.tools.viewer.processed_file import load_processed, save_processed

    path = tmp_path / "kept.h5"
    save_processed(path, [_header_curve("a", 260.0, xrf=0.25)])
    (loaded,) = load_processed(path)
    assert loaded.cf == pytest.approx(260.0)
    assert loaded.thickness == pytest.approx(THICKNESS)
    assert loaded.xrf_bkg == pytest.approx(0.25)
    assert loaded.absolute_scale == pytest.approx(260.0 / THICKNESS)
