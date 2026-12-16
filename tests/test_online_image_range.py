"""Detector image colour range in the online plotter: Auto or fixed Min/Max counts (6.17.0)."""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace

_APP: QtWidgets.QApplication | None = None


def _workspace() -> OnlineAnalysisWorkspace:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    workspace = OnlineAnalysisWorkspace()
    workspace.tabs.setCurrentIndex(1)
    return workspace


def _show(workspace: OnlineAnalysisWorkspace, detector: str, image: np.ndarray, number: int = 1) -> None:
    workspace.update_detector_image(detector, image, {"source_path": f"/d/{detector}/X_S_0140_{number:04d}.h5"})
    workspace.flush_display()


def test_auto_scales_each_image_and_shows_its_range() -> None:
    workspace = _workspace()
    image = np.arange(100.0).reshape(10, 10)
    _show(workspace, "Pil300K", image)
    artist = workspace._image_artists["Pil300K"]
    assert artist.get_clim() == (0.0, float(np.log1p(99.0)))
    assert not workspace.image_range_min["Pil300K"].isEnabled()
    assert workspace.image_range_max["Pil300K"].value() == 99.0  # auto range shown in the boxes
    _show(workspace, "Pil300K", image * 10, 2)
    assert artist.get_clim()[1] == float(np.log1p(990.0))


def test_fixed_range_applies_now_and_to_later_images() -> None:
    workspace = _workspace()
    _show(workspace, "Eig1M", np.arange(100.0).reshape(10, 10))
    workspace.image_range_auto["Eig1M"].setChecked(False)
    assert workspace.image_range_min["Eig1M"].isEnabled()
    workspace.image_range_min["Eig1M"].setValue(5.0)
    workspace.image_range_max["Eig1M"].setValue(50.0)
    artist = workspace._image_artists["Eig1M"]
    assert artist.get_clim() == (float(np.log1p(5.0)), float(np.log1p(50.0)))  # current image redrawn
    gaps = np.arange(100.0).reshape(10, 10)
    gaps[0, 0] = 4.0e9  # e.g. an Eiger gap pixel
    _show(workspace, "Eig1M", gaps, 2)
    assert artist.get_clim() == (float(np.log1p(5.0)), float(np.log1p(50.0)))
    assert workspace.image_range("Pil300K") is None  # each detector has its own setting
    workspace.image_range_auto["Eig1M"].setChecked(True)
    assert artist.get_clim()[1] == float(np.log1p(4.0e9))


def test_max_below_min_keeps_the_image_and_marks_the_boxes() -> None:
    workspace = _workspace()
    _show(workspace, "Pil300K", np.arange(100.0).reshape(10, 10))
    workspace.set_image_range("Pil300K", (10.0, 60.0))
    workspace.image_range_max["Pil300K"].setValue(3.0)
    assert workspace._image_artists["Pil300K"].get_clim() == (float(np.log1p(10.0)), float(np.log1p(60.0)))
    assert "background" in workspace.image_range_max["Pil300K"].styleSheet()
    assert workspace.image_range_min["Pil300K"].value() == 10.0  # not overwritten by an auto range


def test_range_state_round_trips_and_follows_the_detector_mode() -> None:
    workspace = _workspace()
    workspace.set_image_range("Eig1M", (2.0, 500.0))
    state = json.loads(json.dumps(workspace.image_range_state()))
    assert state == {"Pil300K": None, "Eig1M": [2.0, 500.0]}
    other = _workspace()
    other.restore_image_range_state(state)
    assert other.image_range("Eig1M") == (2.0, 500.0) and other.image_range("Pil300K") is None
    other.restore_image_range_state({"Eig1M": "junk"})  # ignored
    assert other.image_range("Eig1M") == (2.0, 500.0)
    other.set_detectors(("Eig1M",))
    assert other.image_range_boxes["Pil300K"].isHidden() and not other.image_range_boxes["Eig1M"].isHidden()


def test_preview_blanks_eiger_gap_pixels() -> None:
    from pathlib import Path
    from types import SimpleNamespace

    from aswaxs_live.tools.online_reducer.engine import OnlineReductionEngine

    received = []
    engine = OnlineReductionEngine.__new__(OnlineReductionEngine)
    engine.image_ready = SimpleNamespace(emit=lambda *args: received.append(args))
    image = np.arange(64, dtype=np.uint32).reshape(8, 8)
    image[3, :] = np.iinfo(np.uint32).max
    plan = SimpleNamespace(frames=1, title="t")
    OnlineReductionEngine._emit_image_preview(engine, "Eig1M", image, Path("x.h5"), plan)
    preview = received[0][1]
    assert np.isnan(preview[3]).all() and np.isfinite(np.delete(preview, 3, axis=0)).all()

    workspace = _workspace()
    _show(workspace, "Eig1M", preview)
    assert workspace._image_artists["Eig1M"].get_clim() == (0.0, float(np.log1p(63.0)))
