"""pyFAI-calib2 running inside the pyFAI setup window.

calib2 keeps everything in a data model (image, mask, detector, calibrant,
wavelength, picked peaks, fitted geometry, saved PONI); its window only shows
that model. We write the HDF5 frames into the model and read everything back,
so the setup window can show what went to pyFAI and what came out of it.

pyFAI.gui is not a public API: these classes follow pyFAI 2026.5. The tests build
the embedded window, so an incompatible pyFAI shows up there.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aswaxs_live.app.qt import QtCore, QtWidgets, Signal
from aswaxs_live.paths import settings_file

HC_KEV_ANGSTROM = 12.398419843320026
CALIB2_SETTINGS_NAME = "pyfai_calib2_embedded.ini"
CALIB2_TASK_TITLES = ("Experiment settings", "Mask", "Peak picking", "Geometry fitting", "Cake & integration")
TASK_EXPERIMENT, TASK_MASK, TASK_PEAKS, TASK_GEOMETRY, TASK_INTEGRATION = range(5)
DEFAULT_CALIBRANT = "AgBh"


def _pyfai_gui():
    """Import calib2's GUI on our PySide6 binding (silx picks the binding already loaded)."""
    import silx.gui.utils.matplotlib  # noqa: F401  calib2 expects silx to set matplotlib up first
    from silx.gui import qt as silx_qt

    if silx_qt.BINDING != "PySide6":
        raise RuntimeError(f"silx chose Qt binding {silx_qt.BINDING}; FrameByFrame runs on PySide6 only.")
    from pyFAI import resources

    resources.silx_integration()
    from pyFAI.gui.CalibrationContext import CalibrationContext
    from pyFAI.gui.CalibrationWindow import CalibrationWindow

    class _NamedStepsWindow(CalibrationWindow):
        """calib2's window that keeps its step names: below 1100 px calib2 shrinks the step
        list to icons and brings the names back only above 1500 px, which beside our side
        panel would hide them for good."""

        def resizeEvent(self, event):  # noqa: N802  Qt name
            silx_qt.QMainWindow.resizeEvent(self, event)

    return silx_qt, CalibrationContext, _NamedStepsWindow


def _apply_launcher_defaults(model) -> None:
    """Give the model pyFAI-calib2's command-line defaults (wavelength and rot3 fixed in the fit,
    1024 x 360 integration points) by running pyFAI's own setup with no arguments."""
    import sys

    from pyFAI.app import calib2 as calib2_app

    saved = sys.argv
    sys.argv = ["pyFAI-calib2"]
    try:
        options = calib2_app.parse_options()
    finally:
        sys.argv = saved
    calib2_app.setup_model(model, options)


def _reset_geometry(geometry, distance_m: float | None) -> None:
    with geometry.lockContext():
        for value in (
            geometry.distance(),
            geometry.wavelength(),
            geometry.poni1(),
            geometry.poni2(),
            geometry.rotation1(),
            geometry.rotation2(),
            geometry.rotation3(),
        ):
            value.setValue(None)
        if distance_m:
            geometry.distance().setValue(float(distance_m))


@dataclass(frozen=True)
class MaskState:
    masked: int          # pixels masked now (gaps included)
    gap_pixels: int      # of those, detector gaps / overflow sent from the HDF5 frame
    filename: str | None # file the mask was saved to or loaded from in calib2
    saved: bool          # the file holds exactly this mask


class EmbeddedCalib2(QtWidgets.QWidget):
    """pyFAI-calib2's own window as a child widget, driven through its model.

    The Mask step shows the original frame; every other step shows the image
    prepared for ring picking (summed, enhanced). Both have the same shape, so
    the mask, the peaks and the geometry carry over when the image is swapped.
    """

    changed = Signal()  # anything shown in the transfer panel may have changed

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        silx_qt, CalibrationContext, CalibrationWindow = _pyfai_gui()
        # calib2 allows one calibration context per process; a new window takes it over.
        try:
            CalibrationContext.instance()
        except RuntimeError:
            pass
        else:
            CalibrationContext._releaseSingleton()
        ini = settings_file(CALIB2_SETTINGS_NAME)
        ini.parent.mkdir(parents=True, exist_ok=True)
        self._settings = silx_qt.QSettings(str(ini), silx_qt.QSettings.IniFormat)
        self.context = CalibrationContext(self._settings)
        self.context.restoreSettings()
        self.model = self.context.getCalibrationModel()
        _apply_launcher_defaults(self.model)  # without these the wavelength is free in the fit
        self.window = CalibrationWindow(self.context)
        # Deleted after calib2's plots, which still talk to it while being torn down.
        self.model.setParent(self.window)
        self.window.setWindowFlags(QtCore.Qt.WindowType.Widget)  # a QMainWindow used as a child
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.window)
        self._calib_image: tuple[np.ndarray, str] | None = None
        self._mask_image: tuple[np.ndarray, str] | None = None
        self._gap_pixels = 0
        self._setting_image = False
        # (file, mask) as last saved to or loaded from a file in calib2.
        self._saved_mask: tuple[str, np.ndarray] | None = None
        # Each calib2 step has its own plot: fit the image the first time a step shows it.
        self._fitted_tasks: set[int] = set()
        self.window._list.currentRowChanged.connect(self._task_shown)
        self._connect_model()
        if self.model.experimentSettingsModel().calibrantModel().calibrant() is None:
            self._set_calibrant(DEFAULT_CALIBRANT)

    def _connect_model(self) -> None:
        settings = self.model.experimentSettingsModel()
        for signal in (
            settings.image().changed,
            settings.mask().changed,
            settings.mask().filenameChanged,
            settings.detectorModel().changed,
            settings.calibrantModel().changed,
            settings.wavelength().changed,
            settings.poniFile().changed,
            self.model.peakSelectionModel().changed,
            self.model.peakSelectionModel().structureChanged,
            self.model.peakSelectionModel().contentChanged,
            self.model.fittedGeometry().changed,
            # The history says whether the geometry is a fit ("Fitted") or the initial guess ("Init").
            self.model.geometryHistoryModel().structureChanged,
        ):
            signal.connect(self.changed)
        settings.image().changed.connect(self._image_model_changed)
        # A mask file chosen in calib2's Experiment settings.
        settings.mask().filenameChanged.connect(lambda: QtCore.QTimer.singleShot(0, self._remember_mask_file))
        tools = self._mask_tools()
        if tools is not None:
            # Drawing in the Mask step reaches the model only when the step is left: follow it live.
            tools.sigMaskChanged.connect(self.changed)
            # calib2 records the file name of a saved or loaded mask inside a locked model, which
            # emits nothing; and it marks the mask unsynchronized again when the step is left.
            # So follow the Mask step's own save/load and remember what the file holds.
            for name in ("save", "load"):
                original = getattr(tools, name)

                def wrapped(*args, _original=original, **kwargs):
                    result = _original(*args, **kwargs)
                    QtCore.QTimer.singleShot(0, self._remember_mask_file)
                    return result

                setattr(tools, name, wrapped)

    def claim_context(self) -> None:
        """Make this window's context calib2's current one.

        calib2 finds its file dialogs (load mask / image / PONI, save PONI) and units
        through a per-process singleton. If it is missing or belongs to another window,
        those buttons raise inside their click handler and do nothing. So the window
        takes it back whenever it is shown or activated.
        """
        from pyFAI.gui.ApplicationContext import ApplicationContext
        from pyFAI.gui.CalibrationContext import CalibrationContext

        # pyFAI offers no public setter; these are its own (name-mangled) singleton slots.
        ApplicationContext._ApplicationContext__instance = self.context
        CalibrationContext._CalibrationContext__instance = self.context

    def showEvent(self, event) -> None:  # noqa: N802  Qt name
        self.claim_context()
        super().showEvent(event)

    def _remember_mask_file(self) -> None:
        filename = self.model.experimentSettingsModel().mask().filename()
        mask = self.mask_array()
        self._saved_mask = None if not filename or mask is None else (str(filename), mask.copy())
        self.changed.emit()

    def _mask_tools(self):
        from silx.gui.plot.MaskToolsWidget import MaskToolsWidget

        found = self.window._stack.widget(TASK_MASK).findChildren(MaskToolsWidget)
        return found[0] if found else None

    # -- inputs ---------------------------------------------------------------
    def set_dataset(
        self,
        *,
        calib_image: np.ndarray,
        calib_label: str,
        mask_image: np.ndarray,
        mask_label: str,
        gap_mask: np.ndarray,
        detector_name: str | None,
        energy_kev: float | None,
        start_distance_m: float | None,
    ) -> None:
        """A new calibrant file: fill calib2's experiment settings and start it over
        (no peaks, no geometry, no PONI, gap mask only)."""
        from pyFAI import detectors

        settings = self.model.experimentSettingsModel()
        if detector_name:
            settings.detectorModel().setDetector(detectors.detector_factory(str(detector_name)))
        if energy_kev:
            settings.wavelength().setValue(HC_KEV_ANGSTROM / float(energy_kev) * 1e-10)
        self._calib_image = (np.ascontiguousarray(calib_image, dtype=np.float32), calib_label)
        self._mask_image = (np.ascontiguousarray(mask_image, dtype=np.float32), mask_label)
        self._gap_pixels = int(np.count_nonzero(gap_mask))
        self._show_image_for_task(self.current_task())
        with settings.mask().lockContext() as model:
            model.setValue(np.ascontiguousarray(gap_mask, dtype=np.uint8))
            model.setFilename(None)
            model.setSynchronized(False)
        self._saved_mask = None
        self.model.peakSelectionModel().clear()
        self.model.geometryHistoryModel().clear()
        _reset_geometry(self.model.peakGeometry(), None)
        _reset_geometry(self.model.fittedGeometry(), start_distance_m)
        with settings.poniFile().lockContext() as model:
            model.setValue(None)
            model.setSynchronized(True)
        self.go_to_task(TASK_EXPERIMENT)
        self.changed.emit()

    def set_calib_image(self, image: np.ndarray, label: str) -> None:
        """New ring-picking image (other frames summed, other enhancement): peaks and mask stay."""
        self._calib_image = (np.ascontiguousarray(image, dtype=np.float32), label)
        self._show_image_for_task(self.current_task())

    def set_start_distance(self, distance_m: float) -> bool:
        """Before the first fit calib2 starts from this distance (as --dist does); False once fitted."""
        if self.has_fit():
            return False
        self.model.fittedGeometry().distance().setValue(float(distance_m))
        return True

    def _set_calibrant(self, name: str) -> None:
        from pyFAI import calibrant as pyfai_calibrant

        self.model.experimentSettingsModel().calibrantModel().setCalibrant(pyfai_calibrant.CALIBRANT_FACTORY(name))

    def _show_image_for_task(self, row: int) -> None:
        chosen = self._mask_image if row == TASK_MASK else self._calib_image
        if chosen is None:
            return
        image, label = chosen
        settings = self.model.experimentSettingsModel()
        if settings.image().value() is image:
            return
        self._setting_image = True
        try:
            with settings.image().lockContext() as model:
                model.setValue(image)
                model.setFilename(label)
                model.setSynchronized(True)
        finally:
            self._setting_image = False
        self._fitted_tasks.discard(row)

    def _image_model_changed(self) -> None:
        if not self._setting_image:
            # An image opened in calib2's own Experiment settings: stop swapping in ours.
            self._calib_image = self._mask_image = None

    def _task_shown(self, row: int) -> None:
        self._show_image_for_task(row)
        if row >= 0 and row not in self._fitted_tasks:
            QtCore.QTimer.singleShot(100, lambda: self._fit_task_view(row))
        self.changed.emit()

    def _fit_task_view(self, row: int) -> None:
        if self.current_task() == row and self.isVisible():
            self.reset_zoom()
            self._fitted_tasks.add(row)

    def reset_zoom(self) -> None:
        """Fit the image into calib2's plots (they open zoomed out when built hidden)."""
        from silx.gui.plot import PlotWidget

        for plot in self.window.findChildren(PlotWidget):
            if plot.isVisible():
                plot.resetZoom()

    def go_to_task(self, index: int) -> None:
        self.window._list.setCurrentRow(int(index))

    def current_task(self) -> int:
        return int(self.window._list.currentRow())

    def using_our_images(self) -> bool:
        return self._calib_image is not None

    # -- what calib2 holds now ---------------------------------------------------
    def detector_text(self) -> str:
        detector = self.model.experimentSettingsModel().detector()
        if detector is None:
            return "-"
        pixel = f"{detector.pixel1 * 1e6:g} x {detector.pixel2 * 1e6:g} um" if detector.pixel1 else "pixel size unknown"
        shape = "x".join(str(n) for n in detector.max_shape) if detector.max_shape else "?"
        return f"{detector.__class__.__name__} ({pixel}, {shape} px)"

    def calibrant_name(self) -> str | None:
        calibrant = self.model.experimentSettingsModel().calibrantModel().calibrant()
        return None if calibrant is None else str(calibrant.name)

    def wavelength_m(self) -> float | None:
        value = self.model.experimentSettingsModel().wavelength().value()
        return None if value is None else float(value)

    def image_label(self) -> str:
        """Name of the image calib2 shows in this step."""
        return str(self.model.experimentSettingsModel().image().filename() or "-")

    def calib_image_label(self) -> str | None:
        """Name of the image sent for peak picking, geometry and integration (None once replaced in calib2)."""
        return None if self._calib_image is None else self._calib_image[1]

    def mask_state(self) -> MaskState | None:
        mask = self.mask_array()
        if mask is None:
            return None
        filename = self.model.experimentSettingsModel().mask().filename()
        saved = (
            self._saved_mask is not None
            and filename == self._saved_mask[0]
            and self._saved_mask[1].shape == mask.shape
            and np.array_equal(self._saved_mask[1], mask)
        )
        return MaskState(int(np.count_nonzero(mask)), self._gap_pixels, filename or None, saved)

    def mask_array(self) -> np.ndarray | None:
        """The mask as calib2 has it (the Mask step's drawing when that step is open)."""
        mask = self.model.experimentSettingsModel().mask().value()
        if self.current_task() == TASK_MASK:
            tools = self._mask_tools()
            drawn = None if tools is None else tools.getSelectionMask()
            if drawn is not None:
                mask = drawn
        return None if mask is None else np.asarray(mask).astype(bool)

    def peak_rings(self) -> list[tuple[int, int]]:
        """(ring number, picked points) for each picked ring."""
        return [(int(peak.ringNumber()), len(peak)) for peak in self.model.peakSelectionModel()]

    def has_fit(self) -> bool:
        return bool(self.model.fittedGeometry().isValid())

    def refined_fit(self) -> tuple[str, float | None] | None:
        """(label, rms) when the geometry came from pressing Fit or from values typed into calib2;
        None while it is only the initial guess calib2 makes from the peaks."""
        if not self.has_fit():
            return None
        history = self.model.geometryHistoryModel()
        if len(history) == 0:
            return None
        last = history[-1]
        if last.label() not in ("Fitted", "Customed"):
            return None
        rms = last.rms()
        return str(last.label()), (None if rms is None else float(rms))

    def fitted_values(self) -> dict[str, float] | None:
        geometry = self.model.fittedGeometry()
        if not geometry.isValid():
            return None
        return {
            "dist": float(geometry.distance().value()),
            "poni1": float(geometry.poni1().value()),
            "poni2": float(geometry.poni2().value()),
            "rot1": float(geometry.rotation1().value()),
            "rot2": float(geometry.rotation2().value()),
            "rot3": float(geometry.rotation3().value()),
            "wavelength": float(geometry.wavelength().value()),
        }

    def saved_poni(self) -> Path | None:
        """The PONI file calib2 saved (Cake & integration step) or loaded, once it is on disk."""
        poni = self.model.experimentSettingsModel().poniFile()
        value = poni.value()
        if not value or not poni.isSynchronized():
            return None
        path = Path(str(value))
        return path if path.is_file() else None

    def shutdown(self) -> None:
        """Window closed: keep calib2's preferences. The context stays registered, because
        the Dashboard shows the same window again (releasing it broke every file button
        of the reopened window); a new window replaces it."""
        try:
            self.context.saveSettings()
        except Exception:  # noqa: BLE001  colormap/unit preferences only
            pass
