"""pyFAI setup = pyFAI-calib2's own steps inside our window (6.4.0).

Builds the real embedded calib2 (not a mock), so a pyFAI release that changes its
GUI classes fails here instead of at the beamline. Masks and PONI files are saved
with calib2's own code; the side panel must show what went in and what came back.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import fabio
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


def _pump(app, seconds: float = 0.05) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


class _FakeSaveDialog:
    """Stands in for calib2's file dialog, so its own Save-as-PONI code runs."""

    def __init__(self, path: Path):
        self.path = path

    def setOption(self, *_args):  # noqa: N802  Qt name
        pass

    def selectFile(self, *_args):  # noqa: N802
        pass

    def exec(self):
        return 1

    def selectedFiles(self):  # noqa: N802
        return [str(self.path)]

    def selectedNameFilter(self):  # noqa: N802
        return "PONI file (*.poni)"


def _fake_mask_dialog(path: Path, real):
    """Class standing in for QFileDialog in silx's Save-mask code: it 'chooses' *path* as Fit2D .msk."""

    class _Signal:
        def connect(self, *_args):
            pass

    class _Dialog:
        DontUseNativeDialog = real.DontUseNativeDialog
        DontConfirmOverwrite = real.DontConfirmOverwrite
        AnyFile = real.AnyFile
        AcceptSave = real.AcceptSave
        filterSelected = _Signal()

        def __init__(self, *_args):
            pass

        def __getattr__(self, _name):  # setWindowTitle, setOption, setDirectory, close, ...
            return lambda *a, **k: None

        def exec(self):
            return 1

        def selectedNameFilter(self):  # noqa: N802
            return "Fit2D mask (*.msk)"

        def selectedFiles(self):  # noqa: N802
            return [str(path)]

    return _Dialog


def test_steps_are_calib2s_and_the_panel_shows_what_went_in_and_came_back(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui
    from aswaxs_live.tools.pyfai_setup.embedded import CALIB2_TASK_TITLES, TASK_GEOMETRY, TASK_INTEGRATION, TASK_MASK
    from pyFAI.gui.helper import model_transform
    from pyFAI.gui.tasks import IntegrationTask

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ai = _geometry()
    tth = ai.center_array(SHAPE, unit="2th_rad")
    calibrant = CALIBRANT_FACTORY("AgBh")
    calibrant.wavelength = WAVELENGTH_M
    ring_tth = np.asarray(calibrant.get_2th())
    original = _agbh_frame(tth, ring_tth, 1)
    h5 = _write_h5(tmp_path / "agbh_eiger.h5", original)

    window = gui.PreprocessingWindow()
    window.resize(1600, 950)
    window.show()
    calib = window.embedded_calib2
    assert calib is not None and calib.window.isWindow() is False  # inside our window
    steps = [calib.window._list.item(row).text() for row in range(calib.window._list.count())]
    assert steps == list(CALIB2_TASK_TITLES)  # the steps are pyFAI's own
    assert not hasattr(window, "tabs") and not hasattr(window, "mask_editor")

    window.load_hdf5_file(str(h5))
    _pump(app)
    settings = calib.model.experimentSettingsModel()
    image, invalid = window.calibration_image()
    assert type(settings.detector()).__name__ == "Eiger2_1M"
    assert settings.calibrantModel().calibrant().name == "AgBh"
    assert abs(settings.wavelength().value() - WAVELENGTH_M) < 1e-15
    assert abs(calib.model.fittedGeometry().distance().value() - 1.2) < 1e-12  # typical WAXS start
    np.testing.assert_array_equal(settings.image().value(), image)  # ring-picking image (enhanced)
    np.testing.assert_array_equal(settings.mask().value().astype(bool), invalid)  # gaps only
    constraints = calib.model.geometryConstraintsModel()
    assert constraints.wavelength().isFixed() and constraints.rotation3().isFixed()  # calib2's defaults
    assert "Eiger2_1M (75 x 75 um" in window.sent_detector_label.text()
    assert window.sent_energy_label.text().startswith("11.9190 keV")
    assert window.sent_calibrant_label.text() == "AgBh"
    assert window.sent_distance_label.text() == "1200.0 mm (typical for this detector)"
    assert window.sent_gap_label.text() == f"{int(invalid.sum()):,} pixels masked (gaps, overflow)"
    assert "not saved" in window.returned_mask_label.text()
    assert window.returned_peaks_label.text() == "none picked yet"
    assert window.returned_geometry_label.text() == "none yet"
    assert window.returned_poni_label.text().startswith("not saved")

    # Mask step: calib2's own mask tools on the original frame (no summing, no enhancement).
    calib.go_to_task(TASK_MASK)
    _pump(app, 0.2)
    np.testing.assert_array_equal(settings.image().value(), original.astype(np.float32))
    tools = calib._mask_tools()
    np.testing.assert_array_equal(tools.getSelectionMask().astype(bool), invalid)
    assert window.sent_image_label.text() == "agbh_eiger.h5 (enhanced)"  # still names the peak-picking image
    drawn = invalid.copy()
    drawn[100:140, 200:260] = True  # e.g. a beamstop arm
    tools.setSelectionMask(drawn.astype(np.uint8))
    tools.sigMaskChanged.emit()
    _pump(app)
    assert "2,400 beyond the detector gaps" in window.returned_mask_label.text()  # live, while drawing
    assert "not saved" in window.returned_mask_label.text()
    msk = tmp_path / "waxs_mask.msk"
    from silx.gui.plot import MaskToolsWidget as silx_mask_tools

    with monkeypatch.context() as patch:  # scoped: undo() would also drop conftest's APPDATA isolation
        patch.setattr(silx_mask_tools.qt, "QFileDialog", _fake_mask_dialog(msk, silx_mask_tools.qt.QFileDialog))
        tools._saveMask()  # the Mask step's own Save button, Fit2D format
    assert msk.is_file()
    _pump(app)
    np.testing.assert_array_equal(fabio.open(str(msk)).data.astype(bool), drawn)
    assert f"saved: {msk.name}\n{msk.parent}" in window.returned_mask_label.text()

    # Leaving the Mask step: back to the enhanced image; the drawn mask is calib2's mask and still "saved".
    calib.go_to_task(2)
    _pump(app, 0.2)
    np.testing.assert_array_equal(settings.image().value(), image)
    np.testing.assert_array_equal(settings.mask().value().astype(bool), drawn)
    assert f"saved: {msk.name}\n{msk.parent}" in window.returned_mask_label.text()

    # Peaks picked the way calib2's peak picking stores them.
    peaks = calib.model.peakSelectionModel()
    picked = 0
    for number, t in enumerate(ring_tth, start=1):  # AgBh ring 1 falls just off this detector
        on_ring = np.argwhere(~drawn & (np.abs(tth - t) < 0.15 * 75e-6 / TRUE["dist"]))
        if len(on_ring) < 50:
            continue
        peaks.append(model_transform.createRing(on_ring[:: max(1, len(on_ring) // 150)].astype(float), peaks, ringNumber=number))
        picked += 1
        if picked == 3:
            break
    _pump(app)
    assert window.returned_peaks_label.text().startswith("3 ring(s)")

    # Geometry: calib2's initial guess is shown as such, then its own Fit button.
    calib.go_to_task(TASK_GEOMETRY)
    assert _wait(app, calib.has_fit)
    _pump(app)
    assert "initial guess from the peaks: press Fit" in window.returned_geometry_label.text()
    calib.window._stack.widget(TASK_GEOMETRY)._fitButton.click()
    assert _wait(app, lambda: calib.refined_fit() is not None)
    _pump(app)
    assert abs(calib.fitted_values()["dist"] - TRUE["dist"]) < 1e-3
    assert calib.fitted_values()["wavelength"] == WAVELENGTH_M  # fixed, as pyFAI-calib2 does by default
    assert "(fitted, rms" in window.returned_geometry_label.text()

    # Cake & integration: calib2's own Save as PONI; the panel shows the file and remembers the distance.
    calib.go_to_task(TASK_INTEGRATION)
    _pump(app, 0.2)
    poni = tmp_path / "waxs.poni"
    monkeypatch.setattr(IntegrationTask, "createSaveDialog", lambda *a, **k: _FakeSaveDialog(poni))
    calib.window._stack.widget(TASK_INTEGRATION)._savePoniButton.click()
    _pump(app)
    fitted = load_poni(str(poni))
    assert type(fitted.detector).__name__ == "Eiger2_1M" and abs(fitted.pixel1 - 75e-6) < 1e-12
    assert abs(fitted.dist - TRUE["dist"]) < 2e-3 and abs(fitted.wavelength - WAVELENGTH_M) < 1e-15
    assert window.returned_poni_label.text().startswith(f"{poni.name}\n{poni.parent}")
    assert "next Eiger2_1M starts from" in window.returned_poni_label.text()
    assert abs(gui.remembered_distance_m("Eiger2_1M") - fitted.dist) < 1e-9
    assert str(gui.settings_file(gui.SETUP_SETTINGS_NAME)).startswith(str(tmp_path))  # never the real settings

    # Other enhancement: a new ring-picking image, the peaks and the mask stay.
    window.enhance_box.setChecked(False)
    _pump(app)
    assert len(peaks) == 3 and settings.mask().value()[100:140, 200:260].all()
    assert "(raw)" in window.sent_image_label.text()

    # A new file starts calib2 over: no peaks, no fit, gap mask only, the remembered start distance.
    window.load_hdf5_file(str(_write_h5(tmp_path / "agbh_eiger_2.h5", _agbh_frame(tth, ring_tth, 2))))
    _pump(app)
    assert len(peaks) == 0 and not calib.has_fit()
    assert abs(calib.model.fittedGeometry().distance().value() - fitted.dist) < 1e-4  # 0.1 mm box
    assert calib.current_task() == 0
    assert "last PONI saved for this detector" in window.sent_distance_label.text()
    assert "not saved" in window.returned_mask_label.text()
    assert window.returned_poni_label.text().startswith("not saved")
    window.close()


def test_start_distance_edit_reaches_calib2_until_it_has_a_geometry(tmp_path: Path) -> None:
    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    frame = np.random.default_rng(3).poisson(0.5, SHAPE).astype(np.uint32)
    frame[GAP_ROWS, :] = 2**32 - 1
    window = gui.PreprocessingWindow()
    window.show()
    window.load_hdf5_file(str(_write_h5(tmp_path / "frame.h5", frame)))
    window.start_distance_spin.setValue(900.0)
    _pump(app)
    geometry = window.embedded_calib2.model.fittedGeometry()
    assert abs(geometry.distance().value() - 0.9) < 1e-12
    assert window.sent_distance_label.text() == "900.0 mm (entered)"
    window.close()


def test_file_buttons_still_work_after_the_window_is_closed_and_reopened(tmp_path: Path) -> None:
    """The Dashboard keeps one setup window and shows it again after Close. calib2's
    load/save mask and PONI buttons find their file dialog through its context
    singleton; when Close released it, every one of them raised inside its click
    handler and silently did nothing."""
    from pyFAI.gui.ApplicationContext import ApplicationContext
    from pyFAI.gui.CalibrationContext import CalibrationContext
    from pyFAI.gui.tasks.IntegrationTask import createSaveDialog

    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui
    from aswaxs_live.tools.pyfai_setup.embedded import TASK_EXPERIMENT

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = gui.PreprocessingWindow()
    window.show()
    _pump(app)
    window.close()
    _pump(app)
    window.show()  # Dashboard: Tools > pyFAI PONI / Mask Setup, second time
    _pump(app)

    calib2 = window.embedded_calib2
    assert CalibrationContext.instance() is calib2.context
    assert ApplicationContext.instance() is calib2.context
    experiment = calib2.window._stack.widget(TASK_EXPERIMENT)
    experiment.createImageDialog("Load mask image", forMask=True).deleteLater()  # Experiment settings: mask "..."
    createSaveDialog(calib2.window, "Save PONI file", poni=True).deleteLater()  # Cake & integration: Save
    window.close()


def test_a_second_window_takes_the_context_and_the_first_takes_it_back(tmp_path: Path) -> None:
    from pyFAI.gui.CalibrationContext import CalibrationContext

    from aswaxs_live.app.qt import QtWidgets
    from aswaxs_live.tools.pyfai_setup import gui

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    first = gui.PreprocessingWindow()
    first.show()
    second = gui.PreprocessingWindow()
    second.show()
    _pump(app)
    assert CalibrationContext.instance() is second.embedded_calib2.context
    first.activateWindow()
    first.embedded_calib2.claim_context()
    assert CalibrationContext.instance() is first.embedded_calib2.context
    second.close()
    first.close()
