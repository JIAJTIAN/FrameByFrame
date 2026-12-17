"""Mask display on the online plotter's detector images: Off / Hide / Shade (6.19.0)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.online_reducer.workspace import MASK_HIDE, MASK_OFF, MASK_SHADE, OnlineAnalysisWorkspace

_APP: QtWidgets.QApplication | None = None


def _workspace() -> OnlineAnalysisWorkspace:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    workspace = OnlineAnalysisWorkspace()
    workspace.tabs.setCurrentIndex(1)
    return workspace


def _image_and_mask() -> tuple[np.ndarray, np.ndarray]:
    image = np.arange(100.0).reshape(10, 10)
    image[9, 9] = 1.0e6  # a hot beamstop-edge pixel, masked
    mask = np.zeros((10, 10), dtype=bool)
    mask[9, :] = True
    return image, mask


def _show(workspace: OnlineAnalysisWorkspace, detector: str, image: np.ndarray, mask: np.ndarray | None, number: int = 1) -> None:
    metadata = {"source_path": f"/d/{detector}/X_S_0140_{number:04d}.h5"}
    if mask is not None:
        metadata["mask"] = mask
    workspace.update_detector_image(detector, image, metadata)
    workspace.flush_display()


def test_mask_off_by_default_leaves_the_image_unchanged() -> None:
    workspace = _workspace()
    image, mask = _image_and_mask()
    _show(workspace, "Pil300K", image, mask)
    assert workspace.image_mask_mode("Pil300K") == MASK_OFF
    artist = workspace._image_artists["Pil300K"]
    assert np.isfinite(np.asarray(artist.get_array(), dtype=float)).all()
    assert artist.get_clim()[1] == float(np.log1p(1.0e6))
    assert "Pil300K" not in workspace._mask_artists


def test_hide_blanks_masked_pixels_and_leaves_them_out_of_auto_range() -> None:
    workspace = _workspace()
    image, mask = _image_and_mask()
    _show(workspace, "Pil300K", image, mask)
    workspace.set_image_mask_mode("Pil300K", MASK_HIDE)  # redraws the current image
    data = np.ma.filled(np.asarray(workspace._image_artists["Pil300K"].get_array(), dtype=float), np.nan)
    assert np.isnan(data[9]).all() and np.isfinite(data[:9]).all()
    assert workspace._image_artists["Pil300K"].get_clim() == (0.0, float(np.log1p(89.0)))
    assert workspace.image_range_max["Pil300K"].value() == 89.0
    _show(workspace, "Pil300K", image, mask, 2)  # later images too
    data = np.ma.filled(np.asarray(workspace._image_artists["Pil300K"].get_array(), dtype=float), np.nan)
    assert np.isnan(data[9]).all()


def test_shade_overlays_the_mask_and_keeps_the_pixels() -> None:
    workspace = _workspace()
    image, mask = _image_and_mask()
    workspace.set_image_mask_mode("Eig1M", MASK_SHADE)
    _show(workspace, "Eig1M", image, mask)
    data = np.asarray(workspace._image_artists["Eig1M"].get_array(), dtype=float)
    assert np.isfinite(data).all()  # pixels still drawn under the overlay
    assert workspace._image_artists["Eig1M"].get_clim() == (0.0, float(np.log1p(89.0)))
    overlay = workspace._mask_artists["Eig1M"]
    assert overlay.get_visible()
    shown = np.ma.getmaskarray(overlay.get_array())
    assert (~shown == mask).all()  # overlay drawn exactly on the masked pixels
    workspace.set_image_mask_mode("Eig1M", MASK_OFF)
    assert not workspace._mask_artists["Eig1M"].get_visible()


def test_image_without_a_mask_is_drawn_as_before() -> None:
    workspace = _workspace()
    image, _mask = _image_and_mask()
    workspace.set_image_mask_mode("Pil300K", MASK_HIDE)
    _show(workspace, "Pil300K", image, None)
    assert np.isfinite(np.asarray(workspace._image_artists["Pil300K"].get_array(), dtype=float)).all()
    assert not workspace.image_mask_boxes["Pil300K"].isEnabled()  # nothing to apply
    _show(workspace, "Pil300K", image, np.zeros((4, 4), dtype=bool), 2)  # wrong shape: ignored
    assert np.isfinite(np.asarray(workspace._image_artists["Pil300K"].get_array(), dtype=float)).all()


def test_mask_mode_state_round_trips_and_ignores_bad_values() -> None:
    workspace = _workspace()
    workspace.set_image_mask_mode("Eig1M", MASK_SHADE)
    state = workspace.image_mask_state()
    assert state == {"Pil300K": MASK_OFF, "Eig1M": MASK_SHADE}
    other = _workspace()
    other.restore_image_mask_state(state)
    assert other.image_mask_mode("Eig1M") == MASK_SHADE
    other.restore_image_mask_state({"Pil300K": "banana", "Eig1M": 3})
    assert other.image_mask_mode("Pil300K") == MASK_OFF and other.image_mask_mode("Eig1M") == MASK_SHADE
    other.restore_image_mask_state("not a dict")


def test_engine_preview_carries_the_sampled_mask(tmp_path: Path) -> None:
    from aswaxs_live.tools.online_reducer import engine as engine_module

    sent = []

    class _Signal:
        def emit(self, *args):
            sent.append(args)

    class _PlanStub:
        frames, title = 1, "t"

    image = np.arange(1400 * 1400, dtype=np.uint32).reshape(1400, 1400)
    mask = np.zeros_like(image, dtype=bool)
    mask[:10, :] = True
    fake = type("E", (), {"image_ready": _Signal()})()
    engine_module.OnlineReductionEngine._emit_image_preview(fake, "Eig1M", image, tmp_path / "f.h5", _PlanStub(), mask)
    _detector, preview, metadata = sent[0]
    assert metadata["mask"].shape == preview.shape == (700, 700)
    assert metadata["mask"].dtype == bool and metadata["mask"][:5].all() and not metadata["mask"][5:].any()
    sent.clear()
    engine_module.OnlineReductionEngine._emit_image_preview(fake, "Eig1M", image, tmp_path / "f.h5", _PlanStub(), mask[:5])
    assert "mask" not in sent[0][2]  # a mask of another size is not sent


def test_engine_preview_blanks_gap_pixels_of_a_float32_image(tmp_path: Path) -> None:
    """read_frame_inputs gives the engine float32: a uint32 gap pixel arrives as 4294967296.0."""
    from aswaxs_live.tools.online_reducer import engine as engine_module

    sent = []

    class _Signal:
        def emit(self, *args):
            sent.append(args)

    class _PlanStub:
        frames, title = 1, "t"

    raw = np.arange(100, dtype=np.uint32).reshape(10, 10)
    raw[0, 0] = np.iinfo(np.uint32).max
    image = np.asarray(raw, dtype=np.float32)  # what the reader returns
    fake = type("E", (), {"image_ready": _Signal()})()
    engine_module.OnlineReductionEngine._emit_image_preview(fake, "Eig1M", image, tmp_path / "f.h5", _PlanStub())
    preview = sent[0][1]
    assert np.isnan(preview[0, 0]) and np.isfinite(preview.ravel()[1:]).all()
    assert np.nanmax(preview) == 99.0
