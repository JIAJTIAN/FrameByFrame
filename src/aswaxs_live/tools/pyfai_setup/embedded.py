"""pyFAI-calib2 and a silx mask editor running inside the pyFAI setup window.

calib2 keeps everything in a data model (image, mask, detector, calibrant,
wavelength, picked peaks, fitted geometry); its window only shows that model.
We write the inputs into the model and read the fitted geometry back, so our own
steps can run before and after pyFAI's.

pyFAI.gui is not a public API: these classes follow pyFAI 2026.5. The tests build
the embedded window, so an incompatible pyFAI shows up there, and the separate
pyFAI-calib2 launch stays available as a fallback.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aswaxs_live.app.qt import QtCore, QtWidgets, Signal
from aswaxs_live.paths import settings_file

HC_KEV_ANGSTROM = 12.398419843320026
CALIB2_SETTINGS_NAME = "pyfai_calib2_embedded.ini"
CALIB2_TASK_TITLES = ("Experiment settings", "Mask", "Peak picking", "Geometry fitting", "Cake & integration")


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

    return silx_qt, CalibrationContext, CalibrationWindow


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


class EmbeddedCalib2(QtWidgets.QWidget):
    """pyFAI-calib2's own window as a child widget, driven through its model."""

    geometryChanged = Signal()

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
        self.model.fittedGeometry().changed.connect(self.geometryChanged)
        # The history says whether the geometry is a fit ("Fitted") or only the initial guess ("Init").
        self.model.geometryHistoryModel().structureChanged.connect(self.geometryChanged)
        self._closed = False
        # Each calib2 step has its own plot: fit the image the first time a step shows it.
        self._fitted_tasks: set[int] = set()
        self.window._list.currentRowChanged.connect(self._task_shown)

    # -- inputs ---------------------------------------------------------------
    def set_inputs(
        self,
        *,
        image: np.ndarray | None,
        mask: np.ndarray | None,
        detector_name: str | None,
        calibrant_name: str,
        energy_kev: float | None,
        start_distance_m: float | None,
        image_label: str,
        new_dataset: bool,
    ) -> None:
        """Fill calib2's experiment settings. A new dataset also clears peaks and geometry."""
        from pyFAI import calibrant as pyfai_calibrant
        from pyFAI import detectors

        settings = self.model.experimentSettingsModel()
        if detector_name:
            settings.detectorModel().setDetector(detectors.detector_factory(str(detector_name)))
        name = (calibrant_name or "AgBh").strip()
        if name not in pyfai_calibrant.CALIBRANT_FACTORY.all:
            raise ValueError(f"pyFAI does not know calibrant {name!r}.")
        settings.calibrantModel().setCalibrant(pyfai_calibrant.CALIBRANT_FACTORY(name))
        if energy_kev:
            settings.wavelength().setValue(HC_KEV_ANGSTROM / float(energy_kev) * 1e-10)
        if image is not None:  # None: keep the image (and the peaks picked on it)
            with settings.image().lockContext() as model:
                model.setValue(np.ascontiguousarray(image, dtype=np.float32))
                model.setFilename(image_label)
                model.setSynchronized(True)
            with settings.mask().lockContext() as model:
                model.setValue(None if mask is None else np.ascontiguousarray(mask, dtype=np.uint8))
                model.setFilename("FrameByFrame mask (detector gaps + user mask)")
                model.setSynchronized(True)
            self._fitted_tasks.clear()
            self._task_shown(self.current_task())
        if new_dataset:
            self.model.peakSelectionModel().clear()
            self.model.geometryHistoryModel().clear()
            _reset_geometry(self.model.peakGeometry(), None)
            _reset_geometry(self.model.fittedGeometry(), start_distance_m)
            with settings.poniFile().lockContext() as model:
                model.setValue(None)
                model.setSynchronized(True)
            self.go_to_task(0)
        elif start_distance_m and not self.has_fit():
            # Before the first fit calib2 starts from this distance (as --dist does).
            self.model.fittedGeometry().distance().setValue(float(start_distance_m))

    def _task_shown(self, row: int) -> None:
        if row >= 0 and row not in self._fitted_tasks:
            QtCore.QTimer.singleShot(100, lambda: self._fit_task_view(row))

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

    def next_task(self) -> None:
        self.window.nextTask()

    # -- result ---------------------------------------------------------------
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

    def write_poni(self, path: str | Path, *, image_label: str = "") -> Path:
        """Write the fitted geometry as calib2's own "Save as PONI" does."""
        from pyFAI.io import ponifile

        values = self.fitted_values()
        if values is None:
            raise RuntimeError("calib2 has no fitted geometry yet: pick rings and fit first.")
        settings = self.model.experimentSettingsModel()
        detector = settings.detector()
        record = dict(values)
        record["detector"] = detector.__class__.__name__
        record["detector_config"] = detector.get_config()
        if detector.sensor and settings.parallaxCorrection().value():
            record["parallax"] = True
        writer = ponifile.PoniFile(record)
        writer.extra["Calibrant"] = settings.calibrantModel().calibrant().name
        writer.extra["Image"] = image_label or settings.image().filename()
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "wt", encoding="utf-8") as handle:
            writer.write(handle)
        with settings.poniFile().lockContext() as model:
            model.setValue(str(output))
            model.setSynchronized(True)
        return output

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.context.saveSettings()
        except Exception:  # noqa: BLE001  colormap/unit preferences only
            pass
        from pyFAI.gui.CalibrationContext import CalibrationContext

        try:
            if CalibrationContext.instance() is self.context:
                CalibrationContext._releaseSingleton()
        except RuntimeError:
            pass


class EmbeddedMaskEditor(QtWidgets.QWidget):
    """silx image plot with its mask tools, for drawing the mask on the original frame."""

    maskChanged = Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        _pyfai_gui()  # same binding checks and matplotlib order as calib2
        from silx.gui.plot import Plot2D
        from silx.gui.plot.MaskToolsWidget import MaskToolsWidget

        self.plot = Plot2D()
        self.plot.setKeepDataAspectRatio(True)
        self.plot.setYAxisInverted(False)
        self.tools = MaskToolsWidget(plot=self.plot)
        self.tools.setDirection(QtWidgets.QBoxLayout.Direction.TopToBottom)
        tools_scroll = QtWidgets.QScrollArea()
        tools_scroll.setWidgetResizable(True)
        tools_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        tools_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tools_scroll.setWidget(self.tools)
        tools_scroll.setFixedWidth(max(240, self.tools.sizeHint().width() + 20))
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot, 1)
        layout.addWidget(tools_scroll)
        self.tools.sigMaskChanged.connect(self.maskChanged)
        self._pending_mask: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None

    def set_image(self, image: np.ndarray, invalid: np.ndarray, mask: np.ndarray | None, title: str) -> None:
        from silx.gui.colors import Colormap

        from .ring_enhance import display_limits

        shown = np.where(invalid, np.nan, np.asarray(image, dtype=np.float32))
        low, high = display_limits(shown, invalid)
        self.plot.addImage(
            shown,
            legend="frame",
            replace=True,
            resetzoom=True,
            colormap=Colormap(name="magma", normalization="linear", vmin=float(low), vmax=float(high)),
        )
        self.plot.setGraphTitle(title)
        self._shape = tuple(int(n) for n in image.shape)
        self._pending_mask = np.zeros(self._shape, dtype=np.uint8) if mask is None else mask.astype(np.uint8)
        if self.isVisible():
            self._apply_pending_mask()

    def showEvent(self, event) -> None:  # noqa: N802  Qt name
        super().showEvent(event)
        # silx's mask tools follow the plot only while shown, so apply the mask now.
        self._apply_pending_mask()

    def _apply_pending_mask(self) -> None:
        if self._pending_mask is None:
            return
        mask, self._pending_mask = self._pending_mask, None
        if self.tools.setSelectionMask(mask) is None:
            self._pending_mask = mask  # image not active yet; try on next show

    def mask(self) -> np.ndarray | None:
        if self._pending_mask is not None:
            return self._pending_mask.astype(bool)
        mask = self.tools.getSelectionMask()
        if mask is None or self._shape is None or tuple(mask.shape) != self._shape:
            return None
        return mask.astype(bool)
