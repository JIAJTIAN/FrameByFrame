"""Raw detector frames in the viewer: integrated with the online PONI/mask, cached on this PC (6.22.0)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.online_reducer.engine import OnlineReductionEngine
from aswaxs_live.tools.viewer.raw_frames import (
    RawCalibrationError,
    RawFrameReducer,
    default_cache_dir,
    detector_for_raw,
    monitor_for_raw,
)
from test_online_history import SHAPE, _config, _raw


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _reducer(tmp_path: Path) -> tuple[RawFrameReducer, object]:
    config = _config(tmp_path)
    calibrations = {"Pil300K": (config.pil300k_poni, config.pil300k_mask), "Eig1M": (config.eig1m_poni, config.eig1m_mask)}
    return RawFrameReducer(tmp_path / "cache", calibrations, npt=config.npt), config


def _engine_curve(config, raw: Path, detector: str) -> dict:
    engine = OnlineReductionEngine(config)
    curves: list[dict] = []
    errors: list[str] = []
    engine.curve_ready.connect(curves.append)
    engine.error.connect(errors.append)
    engine.initialize()
    engine.reset_detector(detector, "1")
    engine.process_file(detector, str(raw), None)
    engine.finalize_plan(detector, "1")
    assert not errors and curves
    return curves[0]


def test_default_cache_dir_is_local() -> None:
    assert default_cache_dir().parts[-2:] == ("FrameByFrame", "frames_1d_cache")


def test_detector_for_raw(tmp_path: Path) -> None:
    assert detector_for_raw(Path("Y:/x/Sample/Pil300K/a.h5")) == "Pil300K"
    assert detector_for_raw(Path("Y:/x/Sample/Eig1M/a.h5")) == "Eig1M"
    assert detector_for_raw(Path("Y:/x/a.h5"), (32, 32), {"Pil300K": (16, 16), "Eig1M": (32, 32)}) == "Eig1M"
    assert detector_for_raw(Path("Y:/x/a.h5")) is None


def test_monitor_spds_when_partner_exists(tmp_path: Path) -> None:
    waxs_alone = _raw(tmp_path, 9, 1, "Eig1M")
    assert monitor_for_raw(waxs_alone, "Eig1M") == "WPDS"
    _raw(tmp_path, 9, 1, "Pil300K")
    assert monitor_for_raw(waxs_alone, "Eig1M") == "SPDS"
    assert monitor_for_raw(_raw(tmp_path, 9, 2, "Pil300K"), "Pil300K") == "SPDS"


def test_reduce_matches_engine(app, tmp_path: Path) -> None:
    reducer, config = _reducer(tmp_path)
    raw = _raw(tmp_path, 1, 1, "Pil300K")
    _raw(tmp_path, 1, 1, "Eig1M")  # partner: SAXS+WAXS measurement, SPDS monitor like the online pair mode
    curve = reducer.reduce(raw)
    assert reducer.last_source == "integrated"
    assert curve.kind == "SAXS" and curve.level == "monitor" and curve.origin == "raw"
    assert curve.energy_kev == pytest.approx(12.0)
    expected = _engine_curve(config, raw, "Pil300K")
    np.testing.assert_allclose(curve.q, expected["q"], rtol=1e-5)
    np.testing.assert_allclose(curve.intensity, expected["intensity"], rtol=1e-5)
    np.testing.assert_allclose(curve.sigma, expected["sigma"], rtol=1e-5)


def test_second_reduce_hits_cache(app, tmp_path: Path) -> None:
    reducer, _config_ = _reducer(tmp_path)
    raw = _raw(tmp_path, 2, 1, "Pil300K")
    first = reducer.reduce(raw)
    again = RawFrameReducer(reducer.cache_dir, reducer.calibrations, npt=reducer.npt)  # a new session
    second = again.reduce(raw)
    assert again.last_source == "cache"
    assert len(list(reducer.cache_dir.rglob("*.h5"))) == 1
    np.testing.assert_allclose(second.intensity, first.intensity, rtol=1e-6)


def test_uses_existing_frames_1d_row(app, tmp_path: Path) -> None:
    reducer, config = _reducer(tmp_path)
    raw = _raw(tmp_path, 3, 1, "Pil300K")
    expected = _engine_curve(config, raw, "Pil300K")  # writes Extracted/<experiment>/Pil300K/*_frames_1d.h5
    curve = reducer.reduce(raw)
    assert reducer.last_source == "frames_1d"
    assert not reducer.cache_dir.exists() or not list(reducer.cache_dir.rglob("*.h5"))
    np.testing.assert_allclose(curve.intensity, expected["intensity"], rtol=1e-5)


def test_wrong_size_mask_reports_problem(app, tmp_path: Path) -> None:
    reducer, _config_ = _reducer(tmp_path)
    small = tmp_path / "small_mask.npy"
    np.save(small, np.zeros((16, 16), dtype=np.uint8))
    reducer.set_calibration("Pil300K", reducer.calibrations["Pil300K"][0], str(small))
    problem = reducer.calibration_problem("Pil300K", SHAPE)
    assert problem and "16" in problem and "32" in problem
    with pytest.raises(RawCalibrationError):
        reducer.reduce(_raw(tmp_path, 4, 1, "Pil300K"))
    missing = RawFrameReducer(tmp_path / "c2", {}, npt=50)
    assert "no PONI" in missing.calibration_problem("Eig1M", SHAPE)


def test_raw_file_opened_read_only(app, tmp_path: Path) -> None:
    reducer, _config_ = _reducer(tmp_path)
    raw = _raw(tmp_path, 5, 1, "Pil300K")
    os.chmod(raw, stat.S_IREAD)
    try:
        curve = reducer.reduce(raw)
        assert np.isfinite(curve.intensity).any()
    finally:
        os.chmod(raw, stat.S_IREAD | stat.S_IWRITE)


# ---- raw frames in the viewer workspace -------------------------------------------------------

from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace  # noqa: E402


def _workspace_with_raw(tmp_path: Path, frames: int = 3, calibrated: bool = True):
    config = _config(tmp_path)
    paths = []
    for number in range(1, frames + 1):
        paths.append(_raw(tmp_path, 7, number, "Pil300K"))
        paths.append(_raw(tmp_path, 7, number, "Eig1M"))
    workspace = OnlineAnalysisWorkspace(history_path=tmp_path / "history.json")
    workspace.raw_reducer.cache_dir = tmp_path / "cache"
    if calibrated:
        workspace.set_raw_calibrations(
            {"Pil300K": (config.pil300k_poni, config.pil300k_mask), "Eig1M": (config.eig1m_poni, config.eig1m_mask)},
            npt=config.npt,
        )
    workspace.files_panel.add_files([paths[0].parent.parent])
    assert workspace.files_panel.wait_for_loads()
    return workspace, config, paths


def _select_raw_rows(workspace, rows: list[int]) -> None:
    tree = workspace.files_panel.raw_tree
    tree.clearSelection()
    group = tree.topLevelItem(0)
    for row in rows:
        group.child(row).setSelected(True)


def test_raw_rows_listed_and_paired(app, tmp_path: Path) -> None:
    workspace, _config_, paths = _workspace_with_raw(tmp_path)
    tree = workspace.files_panel.raw_tree
    assert tree.isVisibleTo(workspace.files_panel) or not workspace.isVisible()
    assert tree.topLevelItemCount() == 1 and tree.topLevelItem(0).childCount() == 3
    row = tree.topLevelItem(0).child(0)
    assert row.text(0) == paths[0].name and row.text(1) and row.text(2)


def test_plot_raw_frames_integrates_then_plots(app, tmp_path: Path) -> None:
    workspace, _config_, paths = _workspace_with_raw(tmp_path)
    _select_raw_rows(workspace, [0])
    workspace.plot_selected(user=True)
    assert workspace.wait_for_raw()
    labels = [line.get_label() for line in workspace.curve_axis.get_lines()]
    assert labels == [f"Pil300K | {paths[0].name}", f"Eig1M | {paths[1].name}"]
    assert workspace.files_panel.raw_tree.topLevelItem(0).child(0).text(1) == "reduced"


def test_missing_calibration_asks_once(app, tmp_path: Path, monkeypatch) -> None:
    workspace, config, paths = _workspace_with_raw(tmp_path, frames=1, calibrated=False)
    answers = {"Pil300K": [config.pil300k_poni, config.pil300k_mask], "Eig1M": [config.eig1m_poni, config.eig1m_mask]}
    asked: list[str] = []

    def choose(parent, caption, *args, **kwargs):
        asked.append(caption)
        detector = "Pil300K" if "Pil300K" in caption else "Eig1M"
        return answers[detector].pop(0), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", choose)
    _select_raw_rows(workspace, [0])
    workspace.plot_selected(user=True)
    assert workspace.wait_for_raw()
    assert len(asked) == 4  # PONI and mask, once per detector
    assert len(workspace.curve_axis.get_lines()) == 2
    workspace.plot_selected(user=True)
    assert len(asked) == 4


def test_raw_qc_uses_raw_curves(app, tmp_path: Path) -> None:
    workspace, _config_, _paths = _workspace_with_raw(tmp_path)
    _select_raw_rows(workspace, [0, 1, 2])
    workspace.plot_selected(user=True)
    assert workspace.wait_for_raw()
    workspace.run_qc("Pil300K")
    assert workspace.selection_status.text().startswith("QC calculated from 3 ")


def test_single_raw_selection_shows_image(app, tmp_path: Path) -> None:
    workspace, _config_, paths = _workspace_with_raw(tmp_path)
    _select_raw_rows(workspace, [1])
    image, title, mask = workspace._pending_images["Pil300K"]
    assert image.shape == SHAPE and paths[2].name in title and mask is not None


# ---- final review fixes: calibration changes and the live redraw --------------------------------


def test_poni_rewritten_in_place_is_reloaded(app, tmp_path: Path) -> None:
    """The loaded geometry follows the file: a PONI saved again in place is not integrated with the old one."""
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    reducer, config = _reducer(tmp_path)
    first, second = _raw(tmp_path, 1, 1, "Pil300K"), _raw(tmp_path, 1, 2, "Pil300K")
    reducer.reduce(first)
    poni = Path(config.pil300k_poni)
    before = poni.stat().st_mtime_ns
    poni.unlink()
    AzimuthalIntegrator(dist=0.4, poni1=0.0016, poni2=0.0016, pixel1=0.0001, pixel2=0.0001).save(str(poni))
    os.utime(poni, ns=(before + 2_000_000_000, before + 2_000_000_000))
    stale = reducer.reduce(second)
    fresh = RawFrameReducer(tmp_path / "cache_fresh", dict(reducer.calibrations), npt=config.npt).reduce(second)
    np.testing.assert_allclose(stale.q, fresh.q, rtol=1e-6)


def test_calibration_change_drops_raw_curves_and_declined(app, tmp_path: Path) -> None:
    import shutil

    workspace, config, paths = _workspace_with_raw(tmp_path)
    _select_raw_rows(workspace, [0])
    workspace.plot_selected(user=True)
    assert workspace.wait_for_raw()
    assert {curve.kind for curve in workspace._raw_curves.values()} == {"SAXS", "WAXS"}
    workspace._raw_declined.add("Eig1M")
    other = Path(config.pil300k_poni).with_name("other.poni")
    shutil.copy(config.pil300k_poni, other)
    workspace.set_raw_calibrations(
        {"Pil300K": (str(other), config.pil300k_mask), "Eig1M": (config.eig1m_poni, config.eig1m_mask)}
    )
    assert {curve.kind for curve in workspace._raw_curves.values()} == {"WAXS"}  # unchanged Eig1M kept
    assert workspace.files_panel.raw_tree.topLevelItem(0).child(0).text(1) != "reduced"
    assert not workspace._raw_declined  # Setup saved: the user gets asked again


def test_live_redraw_never_starts_raw_work_or_asks(app, tmp_path: Path, monkeypatch) -> None:
    workspace, _config_, _paths = _workspace_with_raw(tmp_path, frames=1, calibrated=False)
    asked: list[str] = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (asked.append(a[1]), ("", ""))[1])
    _select_raw_rows(workspace, [0])
    workspace.plot_selected(switch_tab=False)  # what the live redraw timer calls
    assert asked == [] and workspace._raw_job is None and not workspace._raw_queue


def test_failed_raw_frame_is_not_retried_until_calibration_changes(app, tmp_path: Path, monkeypatch) -> None:
    import aswaxs_live.tools.online_reducer.workspace as module

    workspace, _config_, _paths = _workspace_with_raw(tmp_path, frames=1)
    calls: list[str] = []
    real = module.raw_image_shape

    def counting(path, dataset):
        calls.append(str(path))
        raise OSError("unreadable")

    monkeypatch.setattr(module, "raw_image_shape", counting)
    _select_raw_rows(workspace, [0])
    workspace.plot_selected(user=True)
    first = len(calls)
    assert first and workspace.files_panel.raw_tree.topLevelItem(0).child(0).text(1) == "failed"
    workspace.plot_selected(user=True)
    assert len(calls) == first
    monkeypatch.setattr(module, "raw_image_shape", real)


def test_raw_frame_already_integrating_is_not_queued_again(app, tmp_path: Path) -> None:
    workspace, _config_, _paths = _workspace_with_raw(tmp_path, frames=1)
    _select_raw_rows(workspace, [0])
    files = list(workspace.files_panel.selected_raw_files())
    workspace._start_raw(files)
    assert workspace._raw_job is not None
    workspace._start_raw(files)
    assert workspace._raw_queue == []
    assert workspace.wait_for_raw()


def test_frames_1d_reads_wait_for_the_writer_lock(app, tmp_path: Path) -> None:
    """The live engine appends under curve_file_lock; the viewer's reads must take the same lock."""
    import threading

    from aswaxs_live.reduction.frame_curves import curve_file_lock
    from aswaxs_live.tools.viewer.files_panel import LoadResult, read_h5_file

    workspace, _config_, paths = _workspace_with_raw(tmp_path, frames=1)
    _select_raw_rows(workspace, [0])
    workspace.plot_selected(user=True)
    assert workspace.wait_for_raw()
    reducer = workspace.raw_reducer
    cached = next((reducer.cache_dir / "Pil300K").glob("*_frames_1d.h5"))
    for read in (lambda: read_h5_file(cached, LoadResult()), lambda: reducer._read_row(cached, 0)):
        lock = curve_file_lock(cached)
        lock.acquire()
        worker = threading.Thread(target=read)
        worker.start()
        worker.join(0.3)
        blocked = worker.is_alive()
        lock.release()
        worker.join(5)
        assert blocked
