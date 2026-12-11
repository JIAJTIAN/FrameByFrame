"""Optional ring enhancement of the pyFAI-calib2 image (6.2.11)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import fabio
import h5py
import numpy as np
from pyFAI.massif import Massif

from aswaxs_live.tools.pyfai_setup.ring_enhance import (
    RingEnhancement,
    enhance_rings,
    invalid_pixel_mask,
    sum_frames,
)

SHAPE = (300, 320)
CENTER = (150.0, -120.0)  # beam centre off the detector, as on the WAXS Eig1M
RADII = (200.0, 280.0, 360.0)
GAP_ROWS = slice(140, 148)


def _radius() -> np.ndarray:
    rows, cols = np.indices(SHAPE)
    return np.hypot(rows - CENTER[0], cols - CENTER[1])


def _frame(seed: int, peak: float = 0.6) -> np.ndarray:
    """Count-starved ring frame: mostly zeros and ones, rings barely above background, uint32 gap rows."""
    r = _radius()
    rate = 0.25 + sum(peak * np.exp(-0.5 * ((r - radius) / 2.0) ** 2) for radius in RADII)
    frame = np.random.default_rng(seed).poisson(rate).astype(np.float64)
    frame[GAP_ROWS, :] = 2**32 - 1
    return frame


def test_invalid_pixels_and_frame_sum() -> None:
    a, b = _frame(1), _frame(2)
    b[5, 5] = -1  # Pilatus-style bad pixel flag
    assert invalid_pixel_mask(a)[GAP_ROWS].all() and not invalid_pixel_mask(a)[0].any()
    total, invalid = sum_frames([a, b])
    assert invalid[5, 5] and invalid[GAP_ROWS].all()
    assert total[invalid].max() == 0
    np.testing.assert_array_equal(total[~invalid], (a + b)[~invalid])


def _coverage(image: np.ndarray, invalid: np.ndarray, radius: float) -> float:
    """Click on the ring the way calib2 does; share of the ring band covered by the picked region."""
    massif = Massif(image, mask=invalid.astype(np.int8))
    r = _radius()
    band = ~invalid & (np.abs(r - radius) < 3)
    seeds = np.argwhere(~invalid & (np.abs(r - radius) < 0.5))[::40]
    covered = []
    for seed in seeds:
        peak = massif.nearest_peak(tuple(seed))
        region = None if peak is None else massif.calculate_massif((int(round(peak[0])), int(round(peak[1]))))
        if region is None:
            covered.append(0.0)
            continue
        on_ring = (np.abs(r[region] - radius) < 6).mean()
        covered.append((region & band).sum() / band.sum() * on_ring)
    return float(np.mean(covered))


def test_enhanced_ring_is_picked_as_one_band_and_does_not_move() -> None:
    frame = _frame(3)
    invalid = invalid_pixel_mask(frame)
    raw = np.where(invalid, 0, frame)
    enhanced = enhance_rings(frame, invalid, RingEnhancement())
    assert enhanced.dtype == np.float32 and enhanced[invalid].max() == 0
    for radius in RADII[:2]:
        assert _coverage(raw, invalid, radius) < 0.2
        assert _coverage(enhanced, invalid, radius) > 0.6

    # Ring position: radial profile peak of the enhanced image vs the true radius.
    r = _radius()
    for radius in RADII[:2]:
        sel = ~invalid & (np.abs(r - radius) < 6)
        bins = np.round(r[sel] * 4) / 4
        values = np.unique(bins)
        profile = np.array([enhanced[sel][bins == v].mean() for v in values])
        top = profile >= profile.max() * 0.5
        centre = np.sum(values[top] * profile[top]) / np.sum(profile[top])
        assert abs(centre - radius) < 0.3


def test_disabled_enhancement_is_the_raw_frame_with_gaps_zeroed() -> None:
    frame = _frame(4)
    invalid = invalid_pixel_mask(frame)
    out = enhance_rings(frame, invalid, RingEnhancement(enabled=False))
    np.testing.assert_array_equal(out[~invalid], frame[~invalid].astype(np.float32))
    assert out[invalid].max() == 0


def _write_h5(path: Path, frame: np.ndarray) -> Path:
    with h5py.File(path, "w") as handle:
        handle["entry/data/data"] = frame.astype(np.uint32)
    return path


def test_gui_sums_frames_and_keeps_integration_raw(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui

    monkeypatch.setattr(gui, "PROJECT_ROOT", tmp_path)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    files = [_write_h5(tmp_path / f"agbh_{n}.h5", _frame(10 + n)) for n in range(3)]
    window = gui.PreprocessingWindow()
    window.load_hdf5_file(str(files[0]))
    window.add_extra_frames(files)  # the loaded file itself is skipped
    assert len(window.extra_frames) == 2 and window.frames_label.text() == "3 frames summed"

    window._export_current_edf()
    bridge = window._pyfai_bridge_dir()
    raw = fabio.open(str(bridge / "agbh_0.pyfai_setup.edf")).data
    calib = fabio.open(str(bridge / "agbh_0.pyfai_calib_image.edf")).data
    mask = fabio.open(str(bridge / "agbh_0.pyfai_calib_mask.edf")).data.astype(bool)
    np.testing.assert_array_equal(raw, window.current_image)  # integration bridge stays the raw single frame
    assert mask[GAP_ROWS].all() and mask.sum() == (GAP_ROWS.stop - GAP_ROWS.start) * SHAPE[1]
    expected = enhance_rings(*sum_frames([_frame(10), _frame(11), _frame(12)]), RingEnhancement())
    np.testing.assert_allclose(calib, expected, rtol=1e-5, atol=1e-6)
    record = json.loads((bridge / "agbh_0.pyfai_calib_image.json").read_text(encoding="utf-8"))
    assert record["frames_summed"] == 3 and record["enhancement"]["compression"] == "sqrt"

    window.enhance_box.setChecked(False)  # optional: off gives the raw sum, gaps still masked
    window._export_calibration_edf()
    calib_off = fabio.open(str(bridge / "agbh_0.pyfai_calib_image.edf")).data
    total, invalid = sum_frames([_frame(10), _frame(11), _frame(12)])
    np.testing.assert_allclose(calib_off, total.astype(np.float32))

    assert window._analysis_mask()[GAP_ROWS].all()  # integration masks the gaps too
    window.close()


def test_start_distance_per_detector_and_remembered_from_poni(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui
    from aswaxs_live.tools.pyfai_setup.io_utils import load_hdf5_image, typical_distance_m
    from aswaxs_live.tools.pyfai_setup.processing import _integrate_distance_m

    assert typical_distance_m("Eiger2_1M") == 1.2 and typical_distance_m("Pilatus300k") == 3.55
    eiger = tmp_path / "eiger.h5"
    with h5py.File(eiger, "w") as handle:
        handle["entry/data/data"] = np.zeros((1062, 1028), dtype=np.uint32)  # Eiger2_1M shape
        handle["entry/instrument/NDAttributes/WD_Z"] = 1000.0  # stage position, not the distance
    metadata = load_hdf5_image(eiger).metadata
    assert metadata["detector_name"] == "Eiger2_1M" and metadata["distance_m"] == 1.2
    assert _integrate_distance_m(metadata, "Eiger2_1M") == 1.2  # WD_Z no longer read as the distance

    monkeypatch.setattr(gui, "PROJECT_ROOT", tmp_path)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = gui.PreprocessingWindow()
    window.load_hdf5_file(str(eiger))
    assert window.start_distance_spin.value() == 1200.0
    assert "distance_mm=1200.0" in window.calib2_prefill_label.text()

    poni = tmp_path / "waxs.poni"
    poni.write_text(
        "poni_version: 2.1\nDetector: Eiger2_1M\nDetector_config: {}\nDistance: 1.2473\nPoni1: 0.1\nPoni2: 0.1\n"
        "Rot1: 0\nRot2: 0\nRot3: 0\nWavelength: 1.04e-10\n",
        encoding="utf-8",
    )
    window.load_poni_file(poni)
    assert window.start_distance_spin.value() == 1247.3
    assert abs(window._metadata_distance_m() - 1.2473) < 1e-9
    window.close()

    again = gui.PreprocessingWindow()  # next calibration of this detector starts from the last PONI
    again.load_hdf5_file(str(eiger))
    assert again.start_distance_spin.value() == 1247.3
    assert "last PONI" in again.calib2_prefill_label.text()
    again.start_distance_spin.setValue(900.0)  # hand-entered value goes to calib2
    assert abs(again._metadata_distance_m() - 0.9) < 1e-9 and "entered" in again.calib2_prefill_label.text()
    again.close()


def test_mask_bridge_is_the_original_frame_and_pixel_size_is_not_the_sample_stage(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui
    from aswaxs_live.tools.pyfai_setup.io_utils import load_hdf5_image
    from aswaxs_live.tools.pyfai_setup.processing import _geometry_config_from_h5_metadata

    eiger = tmp_path / "eiger.h5"
    rng = np.random.default_rng(5)
    original = rng.poisson(0.5, (1062, 1028)).astype(np.uint32)
    original[500:540, :] = 2**32 - 1
    with h5py.File(eiger, "w") as handle:
        handle["entry/data/data"] = original
        handle["entry/instrument/NDAttributes/Sx"] = -431.8965  # sample stage, mm
        handle["entry/instrument/NDAttributes/Sy"] = -298.83975
    metadata = load_hdf5_image(eiger).metadata
    assert metadata["pixel_size_um"] == 75.0 and metadata["pixel_size_y_um"] == 75.0  # Eiger2 1M pixels
    assert metadata["sample_stage_position_mm"] == {"Sx": -431.8965, "Sy": -298.83975}
    config = _geometry_config_from_h5_metadata(metadata, (1062, 1028))
    assert config["pixel1"] == 75e-6 and config["pixel2"] == 75e-6

    monkeypatch.setattr(gui, "PROJECT_ROOT", tmp_path)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = gui.PreprocessingWindow()
    window.load_hdf5_file(str(eiger))
    window.add_extra_frames([_write_h5(tmp_path / "more.h5", original)])
    window._export_current_edf()  # enhanced + summed calib2 image
    window._export_mask_edf_bridge()
    drawn_on = fabio.open(str(window.current_mask_edf_path)).data
    np.testing.assert_array_equal(drawn_on, original.astype(np.float32))  # untouched original frame
    assert "Sample stage: Sx=-431.8965" in window.detector_position_label.text()
    window.close()
