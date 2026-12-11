"""pyFAI-calib2 and the mask editor inside the pyFAI setup window (6.3.0).

Builds the real embedded calib2 (not a mock), so a pyFAI release that changes its
GUI classes fails here instead of at the beamline.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
from pyFAI import load as load_poni
from pyFAI.calibrant import CALIBRANT_FACTORY
from pyFAI.detectors import detector_factory
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

SHAPE = (1062, 1028)  # Eiger2_1M
ENERGY_KEV = 11.919
WAVELENGTH_M = 12.398419843320026 / ENERGY_KEV * 1e-10
TRUE = {"dist": 1.17, "poni1": 0.1316, "poni2": -0.0935, "rot1": -0.0616, "rot2": -0.0588, "rot3": 0.0}
GAP_ROWS = slice(514, 551)


def _geometry() -> AzimuthalIntegrator:
    return AzimuthalIntegrator(detector=detector_factory("Eiger2_1M"), wavelength=WAVELENGTH_M, **TRUE)


def _agbh_frame(tth: np.ndarray, ring_tth: np.ndarray, seed: int) -> np.ndarray:
    """AgBh rings at the true geometry, count-starved like the WAXS Eig1M, uint32 gap rows."""
    width = 2.5 * 75e-6 / TRUE["dist"]  # ~2.5 px ring width
    rate = 0.3 + sum(1.5 * np.exp(-0.5 * ((tth - t) / width) ** 2) for t in ring_tth[:4])
    frame = np.random.default_rng(seed).poisson(rate).astype(np.uint32)
    frame[GAP_ROWS, :] = 2**32 - 1
    return frame


def _write_h5(path: Path, frame: np.ndarray) -> Path:
    with h5py.File(path, "w") as handle:
        handle["entry/data/data"] = frame
        handle["entry/instrument/NDAttributes/Mono_Energy"] = ENERGY_KEV
    return path


def _wait(app, condition, timeout: float = 30.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(condition())


def test_calib2_runs_inside_the_window_and_its_fit_becomes_the_poni(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui
    from pyFAI.gui.helper import model_transform

    monkeypatch.setattr(gui, "PROJECT_ROOT", tmp_path)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ai = _geometry()
    tth = ai.center_array(SHAPE, unit="2th_rad")
    calibrant = CALIBRANT_FACTORY("AgBh")
    calibrant.wavelength = WAVELENGTH_M
    ring_tth = np.asarray(calibrant.get_2th())
    h5 = _write_h5(tmp_path / "agbh_eiger.h5", _agbh_frame(tth, ring_tth, 1))

    window = gui.PreprocessingWindow()
    window.resize(1600, 950)
    window.show()
    window.load_hdf5_file(str(h5))
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())][1:3] == ["2. Prepare", "3. Calibrate"]
    window._set_step(gui.STEP_CALIBRATE)
    app.processEvents()

    calib = window.embedded_calib2
    assert calib is not None and window.view_stack.currentWidget() is calib  # inside our window, not a new one
    assert calib.window.isWindow() is False
    settings = calib.model.experimentSettingsModel()
    assert type(settings.detector()).__name__ == "Eiger2_1M"
    assert settings.calibrantModel().calibrant().name == "AgBh"
    assert abs(settings.wavelength().value() - WAVELENGTH_M) < 1e-15
    assert abs(calib.model.fittedGeometry().distance().value() - 1.2) < 1e-12  # typical WAXS start distance
    image, invalid = window.calibration_image()
    np.testing.assert_array_equal(settings.image().value(), image)  # the Prepare (enhanced) image
    assert settings.mask().value()[GAP_ROWS].all() and settings.mask().value().sum() == invalid.sum()
    assert not calib.has_fit() and not window._poni_dirty
    constraints = calib.model.geometryConstraintsModel()
    assert constraints.wavelength().isFixed() and constraints.rotation3().isFixed()  # calib2's defaults

    # Pick three rings the way calib2's peak picking stores them, then press calib2's own Fit button.
    peaks = calib.model.peakSelectionModel()
    picked = 0
    for number, t in enumerate(ring_tth, start=1):  # AgBh ring 1 falls just off this detector
        on_ring = np.argwhere(~invalid & (np.abs(tth - t) < 0.15 * 75e-6 / TRUE["dist"]))
        if len(on_ring) < 50:
            continue
        peaks.append(model_transform.createRing(on_ring[:: max(1, len(on_ring) // 150)].astype(float), peaks, ringNumber=number))
        picked += 1
        if picked == 3:
            break
    calib.go_to_task(3)  # Geometry fitting: initial geometry from the peaks
    assert _wait(app, calib.has_fit)
    # The initial guess is not a calibration: leaving now saves nothing.
    assert calib.refined_fit() is None and not window._poni_dirty
    assert "press Fit" in window.fitted_geometry_label.text()
    window._set_step(gui.STEP_PREPARE)
    assert window.current_poni_path is None
    window._set_step(gui.STEP_CALIBRATE)
    assert len(peaks) == 3  # coming back keeps the picked rings
    calib.go_to_task(3)
    geometry_task = calib.window._stack.widget(3)
    geometry_task._fitButton.click()
    assert _wait(app, lambda: calib.refined_fit() is not None)  # calib2 records "Fitted"
    assert calib.refined_fit()[0] == "Fitted"
    assert abs(calib.fitted_values()["dist"] - TRUE["dist"]) < 1e-3
    assert calib.fitted_values()["wavelength"] == WAVELENGTH_M  # fixed, as pyFAI-calib2 does by default
    assert window._poni_dirty and "not saved yet" in window.fitted_geometry_label.text()

    # Leaving the step writes the fitted geometry as a PONI and uses it.
    window._set_step(gui.STEP_MASK)
    poni_path = window._pyfai_bridge_dir() / "agbh_eiger.poni"
    assert window.current_poni_path == poni_path.resolve() and poni_path.exists()
    fitted = load_poni(str(poni_path))
    assert type(fitted.detector).__name__ == "Eiger2_1M" and abs(fitted.pixel1 - 75e-6) < 1e-12
    assert abs(fitted.dist - TRUE["dist"]) < 2e-3 and abs(fitted.wavelength - WAVELENGTH_M) < 1e-15
    assert abs(gui.remembered_distance_m("Eiger2_1M") - fitted.dist) < 1e-9
    assert not window._poni_dirty and "fitted, rms" in window.fitted_geometry_label.text()
    assert window.fitted_geometry_label.text().endswith("; saved)")

    # Mask step: the editor shows the original frame with the gaps pre-masked; drawing feeds integration.
    editor = window.mask_editor
    assert editor is not None and window.view_stack.currentWidget() is editor
    np.testing.assert_array_equal(editor.mask(), invalid)
    assert window.current_mask is None  # nothing drawn yet
    drawn = invalid.copy()
    drawn[100:140, 200:260] = True  # e.g. a beamstop arm
    editor.tools.setSelectionMask(drawn.astype(np.uint8))
    app.processEvents()
    np.testing.assert_array_equal(window.current_mask, drawn)
    assert window._analysis_mask()[100:140, 200:260].all()
    assert "not saved" in window.mask_path_label.text()

    # Back in Calibrate: the drawn mask reaches calib2, the image and the picked peaks stay.
    window._set_step(gui.STEP_CALIBRATE)
    assert settings.mask().value()[100:140, 200:260].all() and len(peaks) == 3

    # A new file starts calib2 over: no peaks, no fit, back to the remembered start distance.
    window.load_hdf5_file(str(_write_h5(tmp_path / "agbh_eiger_2.h5", _agbh_frame(tth, ring_tth, 2))))
    assert len(peaks) == 0 and not calib.has_fit()
    assert abs(calib.model.fittedGeometry().distance().value() - fitted.dist) < 1e-4  # 0.1 mm box
    assert calib.current_task() == 0
    window.close()


def test_mask_loaded_from_file_shows_in_the_editor(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui
    from aswaxs_live.tools.pyfai_setup.processing import save_mask

    monkeypatch.setattr(gui, "PROJECT_ROOT", tmp_path)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    frame = np.random.default_rng(3).poisson(0.5, SHAPE).astype(np.uint32)
    frame[GAP_ROWS, :] = 2**32 - 1
    window = gui.PreprocessingWindow()
    window.show()
    window.load_hdf5_file(str(_write_h5(tmp_path / "frame.h5", frame)))
    window._set_step(gui.STEP_MASK)
    app.processEvents()
    stored = np.zeros(SHAPE, dtype=bool)
    stored[10:20, 10:20] = True
    path = tmp_path / "beamstop.npy"
    save_mask(path, stored)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window._load_mask_dialog()
    app.processEvents()
    shown = window.mask_editor.mask()
    assert shown[10:20, 10:20].all() and shown[GAP_ROWS].all()  # file mask + gaps
    assert window.current_mask_path == path.resolve()  # pushing it does not count as a new drawing
    window.close()
