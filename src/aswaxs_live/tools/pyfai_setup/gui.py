"""Calibration GUI for HDF5 inspection, EDF export, PONI setup, and masks."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from aswaxs_live.app.qt_runtime import suppress_glx_warning

suppress_glx_warning()

from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets, Signal, Slot

import matplotlib
matplotlib.use("qtagg")
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from pyFAI import load as load_poni

from aswaxs_live.app.theme import apply_tool_theme, fit_window_to_available_screen

from aswaxs_live.paths import settings_file

from .embedded import EmbeddedCalib2, EmbeddedMaskEditor
from .io_utils import DEFAULT_DATASET_PATH, load_hdf5_image, typical_distance_m
from .processing import (
    export_image_as_edf,
    export_mask_as_edf,
    launch_pyfai_calib2,
    launch_pyfai_drawmask,
    launch_pyfai_integrate,
    load_mask,
    load_mask_from_edf,
    load_poni_summary,
    save_mask,
    write_pyfai_integrate_config,
)
from .ring_enhance import (
    RingEnhancement,
    display_limits,
    enhance_rings,
    invalid_pixel_mask,
    sum_frames,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SETUP_SETTINGS_NAME = "pyfai_setup_settings.json"
STEP_LOAD, STEP_PREPARE, STEP_CALIBRATE, STEP_MASK, STEP_INTEGRATE = range(5)
STEP_TITLES = ("Load", "Prepare", "Calibrate", "Mask", "Integrate")


def _read_setup_settings() -> dict:
    try:
        data = json.loads(settings_file(SETUP_SETTINGS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def remembered_distance_m(detector_name: object) -> float | None:
    """Distance of the last PONI loaded for this detector, if any."""
    value = _read_setup_settings().get("start_distance_m", {}).get(str(detector_name or "unknown"))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def remember_distance_m(detector_name: object, distance_m: float) -> None:
    data = _read_setup_settings()
    distances = data.get("start_distance_m")
    if not isinstance(distances, dict):
        distances = {}
    distances[str(detector_name or "unknown")] = float(distance_m)
    data["start_distance_m"] = distances
    path = settings_file(SETUP_SETTINGS_NAME)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass  # a starting guess is not worth failing over


class PreprocessingWindow(QtWidgets.QMainWindow):
    """Interactive pyFAI setup window; scientific reduction happens elsewhere."""
    def __init__(self, initial_path: str | None = None):
        super().__init__()
        self.setWindowTitle("FrameByFrame-ASWAXS pyFAI Setup")

        self.current_file: Path | None = None
        self.current_image: np.ndarray | None = None
        self.current_dataset_path = DEFAULT_DATASET_PATH
        self.current_metadata: dict[str, object] = {}
        self.current_mask: np.ndarray | None = None
        self.current_mask_path: Path | None = None
        self.current_poni_path: Path | None = None
        self.current_edf_path: Path | None = None
        self.current_mask_edf_path: Path | None = None
        self.current_integrate_config_path: Path | None = None
        self.current_integrate_output_dir: Path | None = None
        self.current_radial_curve: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # Extra calibrant frames summed with the loaded one for ring picking only.
        self.extra_frames: list[tuple[Path, np.ndarray]] = []
        self.current_calib_edf_path: Path | None = None
        self.current_calib_mask_path: Path | None = None
        self._enhanced_cache: tuple[tuple, np.ndarray, np.ndarray] | None = None
        self._calib2_process = None
        # pyFAI-calib2 and the mask editor run inside this window (created on first use).
        self.embedded_calib2: EmbeddedCalib2 | None = None
        self.mask_editor: EmbeddedMaskEditor | None = None
        self._calib2_image_key: tuple | None = None
        self._calib2_settings_key: tuple | None = None
        self._poni_dirty = False  # calib2 has a fit not yet written as a PONI
        self._saved_fit_values: dict[str, float] | None = None
        self._mask_editor_file: Path | None = None
        self._mask_from_editor: object = None
        self._pushing_mask = False
        self._step = STEP_LOAD
        self._drawmask_process = None
        self._integrate_process = None

        self._build_ui()
        self._build_menus()
        apply_tool_theme(self)
        self.tabs.tabBar().setUsesScrollButtons(False)
        self.tabs.tabBar().setStyleSheet(
            "QTabBar::tab { min-width: 70px; padding: 5px 8px; }"
        )
        fit_window_to_available_screen(self, (1680, 1020), minimum=(900, 640))
        if initial_path:
            self.load_hdf5_file(initial_path)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.main_splitter = QtWidgets.QSplitter()
        root.addWidget(self.main_splitter)

        left = QtWidgets.QScrollArea()
        left.setWidgetResizable(True)
        left_content = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_content)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(10)
        left.setWidget(left_content)
        left.setMinimumWidth(440)
        left.setMaximumWidth(520)
        self.main_splitter.addWidget(left)

        figure_widget = QtWidgets.QWidget()
        figure_layout = QtWidgets.QVBoxLayout(figure_widget)
        figure_layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(12, 9))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.image_ax = self.figure.add_subplot(111)
        figure_layout.addWidget(self.toolbar)
        figure_layout.addWidget(self.canvas)
        self.view_stack = QtWidgets.QStackedWidget()
        self.view_stack.addWidget(figure_widget)
        self.main_splitter.addWidget(self.view_stack)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([460, 1200])

        self.tabs = QtWidgets.QTabWidget()
        left_layout.addWidget(self.tabs, 1)

        def _make_tab(title: str) -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            content = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(content)
            layout.setContentsMargins(0, 4, 0, 4)
            layout.setSpacing(10)
            scroll.setWidget(content)
            self.tabs.addTab(scroll, title)
            return content, layout

        self.load_tab, self.load_layout = _make_tab("1. Load")
        self.prepare_tab, self.prepare_layout = _make_tab("2. Prepare")
        self.calibration_tab, self.calibration_layout = _make_tab("3. Calibrate")
        self.mask_tab, self.mask_layout = _make_tab("4. Mask")
        self.integrate_tab, self.integrate_layout = _make_tab("5. Integrate")

        self._build_load_group()
        self._build_prepare_group()
        self._build_calibration_group()
        self._build_mask_group()
        self._build_integrate_group()
        for page_layout in (
            self.load_layout,
            self.prepare_layout,
            self.calibration_layout,
            self.mask_layout,
            self.integrate_layout,
        ):
            page_layout.addStretch(1)

        navigation = QtWidgets.QHBoxLayout()
        self.step_back_button = QtWidgets.QPushButton("Back")
        self.step_next_button = QtWidgets.QPushButton("Next")
        self.step_next_button.setObjectName("PrimaryActionButton")
        self.step_back_button.clicked.connect(lambda: self._set_step(self.tabs.currentIndex() - 1))
        self.step_next_button.clicked.connect(lambda: self._set_step(self.tabs.currentIndex() + 1))
        navigation.addWidget(self.step_back_button)
        navigation.addStretch(1)
        navigation.addWidget(self.step_next_button)
        left_layout.addLayout(navigation)
        self.tabs.currentChanged.connect(self._step_changed)
        self._step_changed(0)

        self.status_label = QtWidgets.QLabel("Load an HDF5 file to begin.")
        self.status_label.setObjectName("ToolStatus")
        self.status_label.setWordWrap(True)
        left_layout.addWidget(self.status_label)

    def _build_load_group(self) -> None:
        self.file_path_edit = QtWidgets.QLineEdit(self)
        self.file_path_edit.hide()
        self.dataset_path_edit = QtWidgets.QLineEdit(DEFAULT_DATASET_PATH, self)
        self.dataset_path_edit.hide()

        open_btn = QtWidgets.QPushButton("Open HDF5 File...")
        open_btn.setObjectName("PrimaryActionButton")
        open_btn.setMinimumHeight(32)
        open_btn.clicked.connect(self._browse_hdf5)
        self.load_layout.addWidget(open_btn)

        info_box = QtWidgets.QGroupBox("Loaded File")
        info_form = QtWidgets.QFormLayout(info_box)
        info_form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.file_info_label = QtWidgets.QLabel("No file loaded.")
        self.file_info_label.setWordWrap(True)
        self.detector_info_label = QtWidgets.QLabel("-")
        self.detector_info_label.setWordWrap(True)
        self.metadata_label = QtWidgets.QLabel("-")
        self.metadata_label.setWordWrap(True)
        self.detector_position_label = QtWidgets.QLabel("-")
        self.detector_position_label.setWordWrap(True)
        info_form.addRow("File", self.file_info_label)
        info_form.addRow("Detector", self.detector_info_label)
        info_form.addRow("Metadata", self.metadata_label)
        info_form.addRow("Position", self.detector_position_label)
        self.load_layout.addWidget(info_box)

    def _build_menus(self) -> None:
        file_menu = self.file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open HDF5...", self._browse_hdf5, QtGui.QKeySequence.StandardKey.Open)
        file_menu.addAction("HDF5 Dataset Path...", self._edit_dataset_path)
        file_menu.addSeparator()
        file_menu.addAction("Load PONI...", self._load_poni_dialog)
        file_menu.addAction("Load Mask...", self._load_mask_dialog)
        file_menu.addAction("Save Mask...", self._save_mask_dialog)
        file_menu.addAction("Save Radial I(q)...", self._save_current_radial_curve)
        file_menu.addSeparator()
        file_menu.addAction("Close", self.close, QtGui.QKeySequence.StandardKey.Close)

        view_menu = self.view_menu = self.menuBar().addMenu("View")
        for index, label in enumerate(STEP_TITLES):
            view_menu.addAction(label, lambda _checked=False, step=index: self._set_step(step))

    def _edit_dataset_path(self) -> None:
        value, accepted = QtWidgets.QInputDialog.getText(
            self,
            "HDF5 Dataset Path",
            "Image dataset path",
            text=self.dataset_path_edit.text().strip() or DEFAULT_DATASET_PATH,
        )
        if accepted and value.strip():
            self.dataset_path_edit.setText(value.strip())
            self.status_label.setText(f"HDF5 image dataset: {value.strip()}")

    def _set_step(self, index: int) -> None:
        self.tabs.setCurrentIndex(max(0, min(index, self.tabs.count() - 1)))

    def _step_changed(self, index: int) -> None:
        previous, self._step = self._step, index
        self.step_back_button.setEnabled(index > 0)
        self.step_next_button.setVisible(index < self.tabs.count() - 1)
        if not hasattr(self, "status_label"):
            return  # still building the window
        if previous == STEP_CALIBRATE and index != STEP_CALIBRATE:
            self._save_fitted_poni_if_new()
        self._show_step_view(index)

    def _show_step_view(self, index: int) -> None:
        """Right side: calib2 in Calibrate, the mask editor in Mask, the image view otherwise."""
        if self.current_image is not None:
            if index == STEP_CALIBRATE and self._show_calib2():
                return
            if index == STEP_MASK and self._show_mask_editor():
                return
        self.view_stack.setCurrentIndex(0)
        self._update_image_view()

    def _build_integrate_group(self) -> None:
        settings_box = QtWidgets.QGroupBox("Integration Settings")
        settings_form = QtWidgets.QFormLayout(settings_box)

        self.integrate_npt_spin = QtWidgets.QSpinBox()
        self.integrate_npt_spin.setRange(16, 20000)
        self.integrate_npt_spin.setValue(1000)
        self.integrate_unit_edit = QtWidgets.QLineEdit("q_A^-1")

        self.azimuth_min_spin = QtWidgets.QDoubleSpinBox()
        self.azimuth_min_spin.setRange(-360.0, 360.0)
        self.azimuth_min_spin.setDecimals(3)
        self.azimuth_min_spin.setValue(-180.0)
        self.azimuth_max_spin = QtWidgets.QDoubleSpinBox()
        self.azimuth_max_spin.setRange(-360.0, 360.0)
        self.azimuth_max_spin.setDecimals(3)
        self.azimuth_max_spin.setValue(180.0)
        azimuth_row = QtWidgets.QWidget()
        azimuth_layout = QtWidgets.QHBoxLayout(azimuth_row)
        azimuth_layout.setContentsMargins(0, 0, 0, 0)
        azimuth_layout.addWidget(QtWidgets.QLabel("min"))
        azimuth_layout.addWidget(self.azimuth_min_spin)
        azimuth_layout.addWidget(QtWidgets.QLabel("max"))
        azimuth_layout.addWidget(self.azimuth_max_spin)
        azimuth_layout.addWidget(QtWidgets.QLabel("deg"))

        self.integrate_output_dir_edit = QtWidgets.QLineEdit()
        self.integrate_output_dir_edit.setPlaceholderText("Output folder...")
        browse_output_btn = QtWidgets.QPushButton("Browse")
        browse_output_btn.clicked.connect(self._browse_integrate_output_dir)
        output_row = QtWidgets.QWidget()
        output_layout = QtWidgets.QHBoxLayout(output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.addWidget(self.integrate_output_dir_edit, 1)
        output_layout.addWidget(browse_output_btn)

        settings_form.addRow("Radial bins", self.integrate_npt_spin)
        settings_form.addRow("Unit", self.integrate_unit_edit)
        settings_form.addRow("Azimuth", azimuth_row)
        settings_form.addRow("Output folder", output_row)
        self.integrate_layout.addWidget(settings_box)

        integrate_now_btn = QtWidgets.QPushButton("Integrate Current Image")
        integrate_now_btn.setObjectName("PrimaryActionButton")
        integrate_now_btn.setMinimumHeight(32)
        integrate_now_btn.clicked.connect(self._integrate_current_image)
        self.integrate_layout.addWidget(integrate_now_btn)

        secondary_row = QtWidgets.QWidget()
        secondary_layout = QtWidgets.QHBoxLayout(secondary_row)
        secondary_layout.setContentsMargins(0, 0, 0, 0)
        save_curve_btn = QtWidgets.QPushButton("Save I(q)")
        save_curve_btn.clicked.connect(self._save_current_radial_curve)
        launch_integrate_btn = QtWidgets.QPushButton("Launch pyFAI-integrate")
        launch_integrate_btn.clicked.connect(self._launch_integrate)
        secondary_layout.addWidget(save_curve_btn)
        secondary_layout.addWidget(launch_integrate_btn)
        self.integrate_layout.addWidget(secondary_row)

        status_box = QtWidgets.QGroupBox("Status")
        status_vbox = QtWidgets.QVBoxLayout(status_box)
        status_vbox.setContentsMargins(8, 4, 8, 6)
        status_vbox.setSpacing(4)

        def _int_row(lbl_text: str) -> QtWidgets.QLineEdit:
            rw = QtWidgets.QWidget()
            rl = QtWidgets.QHBoxLayout(rw)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(6)
            lw = QtWidgets.QLabel(lbl_text + ":")
            lw.setFixedWidth(92)
            lw.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            field = QtWidgets.QLineEdit("-")
            field.setReadOnly(True)
            field.setFrame(False)
            field.setStyleSheet("background: transparent; border: none; padding: 0;")
            rl.addWidget(lw)
            rl.addWidget(field, 1)
            status_vbox.addWidget(rw)
            return field

        self.integrate_note_label = QtWidgets.QLabel("")
        self.integrate_note_label.hide()
        self.integrate_config_label = _int_row("Config")
        self.integrate_output_label = _int_row("Output")
        self.integrate_layout.addWidget(status_box)

    def _build_prepare_group(self) -> None:
        cal_row = QtWidgets.QWidget()
        cal_layout = QtWidgets.QHBoxLayout(cal_row)
        cal_layout.setContentsMargins(0, 0, 0, 0)
        cal_layout.addWidget(QtWidgets.QLabel("Calibrant:"))
        self.calibrant_edit = QtWidgets.QLineEdit("AgBh")
        self.calibrant_edit.setMaximumWidth(120)
        cal_layout.addWidget(self.calibrant_edit)
        cal_layout.addSpacing(12)
        cal_layout.addWidget(QtWidgets.QLabel("Start distance:"))
        self.start_distance_spin = QtWidgets.QDoubleSpinBox()
        self.start_distance_spin.setRange(10.0, 20000.0)
        self.start_distance_spin.setDecimals(1)
        self.start_distance_spin.setSingleStep(10.0)
        self.start_distance_spin.setSuffix(" mm")
        self.start_distance_spin.setValue(typical_distance_m(None) * 1000.0)
        self.start_distance_spin.setToolTip(
            "Sample-detector distance pyFAI-calib2 starts from. A guess far off (several times) makes calib2\n"
            "assign the wrong rings. Filled from the last PONI loaded for this detector, otherwise a typical\n"
            "value (WAXS Eig1M 1200 mm, SAXS Pil300K 3550 mm). The WAXS stage readback WD_Z is not the distance."
        )
        self.start_distance_spin.valueChanged.connect(self._start_distance_changed)
        cal_layout.addWidget(self.start_distance_spin)
        cal_layout.addStretch(1)
        self.prepare_layout.addWidget(cal_row)
        self._build_enhance_group()

    def _build_calibration_group(self) -> None:
        note = QtWidgets.QLabel(
            "pyFAI-calib2 runs on the right with the image from Prepare. The detector, calibrant, energy, "
            "start distance and detector-gap mask are already filled in. Pick the rings and fit the geometry "
            "there. When you leave this step, the fitted geometry is saved as a PONI and used for the mask "
            "and integration."
        )
        note.setWordWrap(True)
        note.setObjectName("BuilderReview")
        self.calibration_layout.addWidget(note)
        self.calib2_error_label = QtWidgets.QLabel("")
        self.calib2_error_label.setWordWrap(True)
        self.calib2_error_label.hide()
        self.calibration_layout.addWidget(self.calib2_error_label)

        poni_row = QtWidgets.QWidget()
        poni_layout = QtWidgets.QHBoxLayout(poni_row)
        poni_layout.setContentsMargins(0, 0, 0, 0)
        self.save_poni_button = QtWidgets.QPushButton("Save PONI As...")
        self.save_poni_button.setObjectName("PrimaryActionButton")
        self.save_poni_button.setToolTip("Write the geometry fitted in calib2 to a PONI file of your choice and use it.")
        self.save_poni_button.clicked.connect(self._save_poni_as_dialog)
        load_poni_button = QtWidgets.QPushButton("Load PONI File...")
        load_poni_button.clicked.connect(self._load_poni_dialog)
        for btn in (self.save_poni_button, load_poni_button):
            btn.setMinimumHeight(30)
            poni_layout.addWidget(btn)
        self.calibration_layout.addWidget(poni_row)

        status_box = QtWidgets.QGroupBox("Status")
        status_vbox = QtWidgets.QVBoxLayout(status_box)
        status_vbox.setContentsMargins(8, 4, 8, 6)
        status_vbox.setSpacing(4)

        def _cal_row(lbl_text: str) -> QtWidgets.QLineEdit:
            rw = QtWidgets.QWidget()
            rl = QtWidgets.QHBoxLayout(rw)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(6)
            lw = QtWidgets.QLabel(lbl_text + ":")
            lw.setFixedWidth(92)
            lw.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            field = QtWidgets.QLineEdit("-")
            field.setReadOnly(True)
            field.setFrame(False)
            field.setStyleSheet("background: transparent; border: none; padding: 0;")
            rl.addWidget(lw)
            rl.addWidget(field, 1)
            status_vbox.addWidget(rw)
            return field

        self.calib2_prefill_label = _cal_row("calib2 inputs")
        self.fitted_geometry_label = _cal_row("Fitted")
        self.poni_path_label = _cal_row("PONI")
        self.poni_summary_label = _cal_row("PONI summary")
        self.edf_path_label = _cal_row("EDF bridge")
        self.calibration_layout.addWidget(status_box)

        fallback = QtWidgets.QGroupBox("Separate pyFAI-calib2 window (fallback)")
        fallback_layout = QtWidgets.QVBoxLayout(fallback)
        fallback_note = QtWidgets.QLabel(
            "Opens pyFAI-calib2 as its own program on the same image and mask. Save the .poni there, "
            "then load it here."
        )
        fallback_note.setWordWrap(True)
        export_button = QtWidgets.QPushButton("Export EDF Bridge")
        export_button.clicked.connect(self._export_current_edf)
        calib2_button = QtWidgets.QPushButton("Open Separate pyFAI-calib2")
        calib2_button.clicked.connect(self._launch_calib2)
        fallback_layout.addWidget(fallback_note)
        for btn in (export_button, calib2_button):
            fallback_layout.addWidget(btn)
        self.calibration_layout.addWidget(fallback)

    def _build_enhance_group(self) -> None:
        box = self.enhance_box = QtWidgets.QGroupBox("Enhance rings for pyFAI-calib2")
        box.setCheckable(True)
        box.setChecked(True)
        box.setToolTip(
            "pyFAI-calib2 picks a ring as connected pixels brighter than a blurred copy of the image.\n"
            "In a noisy, count-starved frame those pixels break into specks, so it cannot follow a ring\n"
            "your eye sees. Smoothing and background removal join them into a band again.\n"
            "Ring positions are kept; only the image given to calib2 changes."
        )
        form = QtWidgets.QFormLayout(box)
        defaults = RingEnhancement()

        frames_row = QtWidgets.QWidget()
        frames_layout = QtWidgets.QHBoxLayout(frames_row)
        frames_layout.setContentsMargins(0, 0, 0, 0)
        self.frames_label = QtWidgets.QLabel("1 frame")
        add_frames = QtWidgets.QPushButton("Add Frames...")
        add_frames.setToolTip("Sum more exposures of the same calibrant: more counts in the weak rings.")
        add_frames.clicked.connect(self._browse_extra_frames)
        clear_frames = QtWidgets.QPushButton("Clear")
        clear_frames.clicked.connect(self._clear_extra_frames)
        frames_layout.addWidget(self.frames_label, 1)
        frames_layout.addWidget(add_frames)
        frames_layout.addWidget(clear_frames)

        self.smooth_spin = QtWidgets.QDoubleSpinBox()
        self.smooth_spin.setRange(0.0, 20.0)
        self.smooth_spin.setSingleStep(0.5)
        self.smooth_spin.setDecimals(1)
        self.smooth_spin.setSuffix(" px")
        self.smooth_spin.setSpecialValueText("off")
        self.smooth_spin.setValue(defaults.smooth_px)
        self.smooth_spin.setToolTip("Gaussian sigma. 2-4 px for noisy WAXS frames; keep it well below the ring spacing.")
        self.background_spin = QtWidgets.QDoubleSpinBox()
        self.background_spin.setRange(0.0, 300.0)
        self.background_spin.setSingleStep(5.0)
        self.background_spin.setDecimals(0)
        self.background_spin.setSuffix(" px")
        self.background_spin.setSpecialValueText("off")
        self.background_spin.setValue(defaults.background_px)
        self.background_spin.setToolTip(
            "Width of the smooth background removed (diffuse scattering, beamstop halo).\n"
            "Use several times the ring width; 0 = off."
        )
        self.compression_combo = QtWidgets.QComboBox()
        for label, value in (("square root", "sqrt"), ("log", "log"), ("none", "none")):
            self.compression_combo.addItem(label, value)
        self.compression_combo.setToolTip("Brings weak outer rings closer to the strong inner ones.")
        self.hot_pixel_check = QtWidgets.QCheckBox("Remove hot pixels (3x3 median)")
        self.preview_enhanced_check = QtWidgets.QCheckBox("Show the calib2 image in the view")
        self.preview_enhanced_check.setChecked(True)
        note = QtWidgets.QLabel(
            "Used only for picking rings in calib2. Integration and the reduction use the raw image. "
            "Detector gaps and overflow pixels are always masked."
        )
        note.setWordWrap(True)
        note.setObjectName("BuilderReview")

        form.addRow("Frames", frames_row)
        form.addRow("Smoothing", self.smooth_spin)
        form.addRow("Background", self.background_spin)
        form.addRow("Intensity", self.compression_combo)
        form.addRow("", self.hot_pixel_check)
        form.addRow("", self.preview_enhanced_check)
        form.addRow(note)
        self.prepare_layout.addWidget(box)

        box.toggled.connect(self._enhancement_changed)
        self.smooth_spin.valueChanged.connect(self._enhancement_changed)
        self.background_spin.valueChanged.connect(self._enhancement_changed)
        self.compression_combo.currentIndexChanged.connect(self._enhancement_changed)
        self.hot_pixel_check.toggled.connect(self._enhancement_changed)
        self.preview_enhanced_check.toggled.connect(lambda _checked: self._update_image_view())

    def _start_distance_changed(self, value_mm: float) -> None:
        if self.current_image is None:
            return
        self.current_metadata["distance_m"] = float(value_mm) / 1000.0
        self.current_metadata["distance_mm"] = float(value_mm)
        if not getattr(self, "_setting_start_distance", False):
            self.current_metadata["distance_source"] = "entered"
        self._update_calib2_hints()

    def _update_calib2_hints(self) -> None:
        detector_text = self.current_metadata.get("detector_name") or "-"
        energy_text = self.current_metadata.get("mono_energy_keV")
        distance_text = self.current_metadata.get("distance_mm")
        self.calib2_prefill_label.setText(
            f"detector={detector_text}, energy_keV={energy_text if energy_text is not None else '-'}, "
            f"distance_mm={distance_text if distance_text is not None else '-'} "
            f"({self.current_metadata.get('distance_source', '-')})"
        )

    def _set_start_distance(self, distance_m: float, source: str) -> None:
        self._setting_start_distance = True
        try:
            self.start_distance_spin.setValue(float(distance_m) * 1000.0)
            self._start_distance_changed(self.start_distance_spin.value())
        finally:
            self._setting_start_distance = False
        self.current_metadata["distance_source"] = source
        self._update_calib2_hints()

    def ring_enhancement(self) -> RingEnhancement:
        return RingEnhancement(
            enabled=self.enhance_box.isChecked(),
            smooth_px=float(self.smooth_spin.value()),
            background_px=float(self.background_spin.value()),
            compression=str(self.compression_combo.currentData() or "sqrt"),
            hot_pixel_filter=self.hot_pixel_check.isChecked(),
        )

    def _enhancement_changed(self, *_args) -> None:
        self.current_calib_edf_path = None  # re-exported with the new settings
        if self.preview_enhanced_check.isChecked():
            self._update_image_view()

    def _browse_extra_frames(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Load an HDF5 file before adding frames.")
            return
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add calibrant frames to sum", str(self.current_file.parent), "HDF5 files (*.h5 *.hdf5)"
        )
        if paths:
            self.add_extra_frames([Path(path) for path in paths])

    def add_extra_frames(self, paths: list[Path]) -> None:
        """Sum more frames of the same calibrant with the loaded one (ring picking only)."""
        if self.current_image is None or self.current_file is None:
            return
        dataset_path = self.current_dataset_path or DEFAULT_DATASET_PATH
        known = {self.current_file.resolve(), *(path.resolve() for path, _image in self.extra_frames)}
        added, problems = 0, []
        for path in paths:
            resolved = Path(path).expanduser().resolve()
            if resolved in known:
                continue
            try:
                image = load_hdf5_image(resolved, dataset_path=dataset_path).image
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{resolved.name}: {exc}")
                continue
            if image.shape != self.current_image.shape:
                problems.append(f"{resolved.name}: shape {image.shape} differs from {self.current_image.shape}")
                continue
            self.extra_frames.append((resolved, image))
            known.add(resolved)
            added += 1
        self._frames_changed()
        message = f"Added {added} frame(s); summing {len(self.extra_frames) + 1} for calib2."
        if problems:
            message += " Skipped: " + "; ".join(problems)
        self.status_label.setText(message)

    def _clear_extra_frames(self) -> None:
        self.extra_frames = []
        self._frames_changed()

    def _frames_changed(self) -> None:
        count = len(self.extra_frames) + 1
        self.frames_label.setText("1 frame" if count == 1 else f"{count} frames summed")
        self.frames_label.setToolTip(
            "\n".join(str(path) for path in [self.current_file, *(p for p, _i in self.extra_frames)] if path)
        )
        self._enhanced_cache = None
        self._enhancement_changed()

    def calibration_image(self) -> tuple[np.ndarray, np.ndarray]:
        """(image for calib2, invalid-pixel mask): summed frames, enhanced when enabled."""
        assert self.current_image is not None
        settings = self.ring_enhancement()
        key = (len(self.extra_frames), tuple(sorted(settings.to_record().items())))
        if self._enhanced_cache is not None and self._enhanced_cache[0] == key:
            return self._enhanced_cache[1], self._enhanced_cache[2]
        summed, invalid = sum_frames([self.current_image, *(image for _path, image in self.extra_frames)])
        image = enhance_rings(summed, invalid, settings)
        self._enhanced_cache = (key, image, invalid)
        return image, invalid

    def _analysis_mask(self) -> np.ndarray | None:
        """User mask plus pixels that never hold data (gaps, overflow); None when nothing is masked."""
        if self.current_image is None:
            return None
        mask = invalid_pixel_mask(self.current_image)
        if self.current_mask is not None and self.current_mask.shape == mask.shape:
            mask = mask | self.current_mask.astype(bool)
        return mask if mask.any() else None

    def _build_mask_group(self) -> None:
        mask_note = QtWidgets.QLabel(
            "The mask is drawn on the right, on the original frame as loaded: no ring enhancement, "
            "no frame summing. Detector gaps start masked. The mask is used for integration as you draw; "
            "save it as .npy for the reduction."
        )
        mask_note.setWordWrap(True)
        mask_note.setObjectName("BuilderReview")
        self.mask_layout.addWidget(mask_note)
        self.mask_editor_error_label = QtWidgets.QLabel("")
        self.mask_editor_error_label.setWordWrap(True)
        self.mask_editor_error_label.hide()
        self.mask_layout.addWidget(self.mask_editor_error_label)

        save_load_row = QtWidgets.QWidget()
        save_load_layout = QtWidgets.QHBoxLayout(save_load_row)
        save_load_layout.setContentsMargins(0, 0, 0, 0)
        save_mask_button = QtWidgets.QPushButton("Save Mask (.npy)")
        save_mask_button.clicked.connect(self._save_mask_dialog)
        load_mask_button = QtWidgets.QPushButton("Load Mask (.npy)")
        load_mask_button.clicked.connect(self._load_mask_dialog)
        save_load_layout.addWidget(save_mask_button)
        save_load_layout.addWidget(load_mask_button)
        self.mask_layout.addWidget(save_load_row)

        status_box = QtWidgets.QGroupBox("Status")
        status_vbox = QtWidgets.QVBoxLayout(status_box)
        status_vbox.setContentsMargins(8, 4, 8, 6)
        status_vbox.setSpacing(4)

        def _mask_row(lbl_text: str) -> QtWidgets.QLineEdit:
            rw = QtWidgets.QWidget()
            rl = QtWidgets.QHBoxLayout(rw)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(6)
            lw = QtWidgets.QLabel(lbl_text + ":")
            lw.setFixedWidth(92)
            lw.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            field = QtWidgets.QLineEdit("-")
            field.setReadOnly(True)
            field.setFrame(False)
            field.setStyleSheet("background: transparent; border: none; padding: 0;")
            rl.addWidget(lw)
            rl.addWidget(field, 1)
            status_vbox.addWidget(rw)
            return field

        self.mask_path_label = _mask_row("Mask")
        self.mask_stats_label = _mask_row("Masked pixels")
        self.mask_layout.addWidget(status_box)

        fallback = QtWidgets.QGroupBox("Separate pyFAI-drawmask (fallback)")
        fallback_layout = QtWidgets.QVBoxLayout(fallback)
        export_mask_edf_button = QtWidgets.QPushButton("Export Mask EDF Bridge")
        export_mask_edf_button.clicked.connect(self._export_mask_edf_bridge)
        drawmask_button = QtWidgets.QPushButton("Launch pyFAI-drawmask")
        drawmask_button.clicked.connect(self._launch_drawmask)
        import_mask_button = QtWidgets.QPushButton("Import Mask EDF...")
        import_mask_button.clicked.connect(self._import_mask_edf_dialog)
        for btn in (export_mask_edf_button, drawmask_button, import_mask_button):
            fallback_layout.addWidget(btn)
        self.mask_layout.addWidget(fallback)

    def _browse_hdf5(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open HDF5", "", "HDF5 files (*.h5 *.hdf5)")
        if path:
            self.file_path_edit.setText(path)
            self.load_hdf5_file(path)

    def load_hdf5_file(self, path: str) -> None:
        if not path:
            self.status_label.setText("Choose an HDF5 file first.")
            return
        dataset_path = self.dataset_path_edit.text().strip() or DEFAULT_DATASET_PATH
        self._save_fitted_poni_if_new()  # keep a fit of the previous file
        try:
            loaded = load_hdf5_image(path, dataset_path=dataset_path)
        except Exception as exc:
            self.status_label.setText(f"Failed to load HDF5: {exc}")
            return

        self.current_file = loaded.path
        self.current_image = loaded.image
        self.current_dataset_path = loaded.dataset_path
        self.current_metadata = loaded.metadata
        self.current_mask = None
        self.current_mask_path = None
        self.current_poni_path = None
        self.current_edf_path = None
        self.current_mask_edf_path = None
        self.current_integrate_config_path = None
        self.current_integrate_output_dir = None
        self.current_radial_curve = None
        self.current_calib_edf_path = None
        self.extra_frames = []
        self._enhanced_cache = None
        self._calib2_image_key = None  # next push is a new dataset: clears peaks and geometry
        self._calib2_settings_key = None
        self._poni_dirty = False
        self._saved_fit_values = None
        self._mask_editor_file = None
        self._frames_changed()

        self.file_path_edit.setText(str(loaded.path))
        self.dataset_path_edit.setText(loaded.dataset_path)
        self.file_info_label.setText(f"{loaded.path.name} | shape={loaded.image.shape} | dtype={loaded.image.dtype}")
        detector = loaded.metadata.get("detector_name") or "unknown"
        self.detector_info_label.setText(str(detector))
        remembered = remembered_distance_m(loaded.metadata.get("detector_name"))
        if remembered is not None:
            loaded.metadata["distance_m"] = remembered
            loaded.metadata["distance_mm"] = remembered * 1000.0
            loaded.metadata["distance_source"] = "last PONI for this detector"
        distance_source = loaded.metadata.get("distance_source")
        self.metadata_label.setText(
            f"energy_keV={loaded.metadata.get('mono_energy_keV')}, "
            f"start distance_m={loaded.metadata.get('distance_m')} ({distance_source}), "
            f"SPDS_point_detector={loaded.metadata.get('saxs_point_detector')}"
        )
        self.detector_position_label.setText(self._format_detector_positions(loaded.metadata))
        self.edf_path_label.setText("-")
        self.poni_path_label.setText("-")
        self.poni_summary_label.setText("-")
        self.fitted_geometry_label.setText("-")
        self.integrate_config_label.setText("-")
        self.integrate_output_label.setText("-")
        self.integrate_output_dir_edit.setText(str(self._default_integrate_output_dir()))
        self.mask_path_label.setText("-")
        self.mask_stats_label.setText("-")
        self._set_start_distance(float(loaded.metadata["distance_m"]), str(distance_source))
        self._show_step_view(self._step)
        self.status_label.setText("HDF5 loaded. Next: Prepare the calibration image, then Calibrate in pyFAI-calib2.")

    def _format_detector_positions(self, metadata: dict[str, object]) -> str:
        saxs = metadata.get("saxs_detector_position_mm") or metadata.get("saxs_detector_position") or {}
        waxs = metadata.get("waxs_detector_position_with_units") or metadata.get("waxs_detector_position") or {}

        def format_position(values: object) -> str:
            if not isinstance(values, dict) or not values:
                return "-"
            return ", ".join(f"{key}={value}" for key, value in values.items())

        return (
            "Sample stage: "
            + format_position(metadata.get("sample_stage_position_mm") or {})
            + "\nSAXS stage: "
            + format_position(saxs)
            + "\nWAXS detector: "
            + format_position(waxs)
            + "\nNote: linear motor readings are in mm. SPDS is the SAXS point detector; WD_Z is the WAXS stage "
            + "position (not the sample-detector distance); WD_RY is WAXS rotation about y."
        )

    def _default_edf_path(self) -> Path:
        assert self.current_file is not None
        return self._pyfai_bridge_dir() / f"{self.current_file.stem}.pyfai_setup.edf"

    def _default_mask_edf_path(self) -> Path:
        assert self.current_file is not None
        return self._pyfai_bridge_dir() / f"{self.current_file.stem}.pyfai_mask_input.edf"

    def _default_integrate_config_path(self) -> Path:
        assert self.current_file is not None
        return self._pyfai_bridge_dir() / f"{self.current_file.stem}.azimint.json"

    def _default_integrate_output_dir(self) -> Path:
        assert self.current_file is not None
        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        return self._pyfai_bridge_dir() / "integrated" / f"{self.current_file.stem}_{run_stamp}"

    def _browse_integrate_output_dir(self) -> None:
        start = self.integrate_output_dir_edit.text().strip()
        if not start and self.current_file is not None:
            start = str(self._default_integrate_output_dir())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Choose pyFAI-integrate output folder",
            start or str(Path.home()),
        )
        if folder:
            self.integrate_output_dir_edit.setText(folder)

    def _pyfai_bridge_dir(self) -> Path:
        assert self.current_file is not None
        safe_name = "".join(char if char.isalnum() or char in "._-" else "_" for char in self.current_file.stem).strip("._")
        return PROJECT_ROOT / "outputs" / "pyfai_bridge" / (safe_name or "hdf5_image")

    def _export_current_edf(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Load an HDF5 file before exporting EDF.")
            return
        path = self._default_edf_path()
        export_image_as_edf(path, self.current_image, metadata=self.current_metadata)
        self.current_edf_path = path
        calib_path = self._export_calibration_edf()
        self.edf_path_label.setText(str(calib_path))
        self.status_label.setText(f"Exported EDF bridge to {path.name}; calib2 image {calib_path.name}.")

    def _export_calibration_edf(self) -> Path:
        """Write the image calib2 opens, its mask (gaps + user mask) and a note of how it was made."""
        assert self.current_image is not None and self.current_file is not None
        image, invalid = self.calibration_image()
        settings = self.ring_enhancement()
        bridge = self._pyfai_bridge_dir()
        stem = self.current_file.stem
        path = bridge / f"{stem}.pyfai_calib_image.edf"
        export_image_as_edf(path, image, metadata=self.current_metadata)
        mask = invalid.copy()
        if self.current_mask is not None and self.current_mask.shape == mask.shape:
            mask |= self.current_mask.astype(bool)
        self.current_calib_mask_path = bridge / f"{stem}.pyfai_calib_mask.edf" if mask.any() else None
        if self.current_calib_mask_path is not None:
            export_mask_as_edf(self.current_calib_mask_path, mask)
        record = {
            "purpose": "image for pyFAI-calib2 ring picking only; integrate the raw frames",
            "source_files": [str(self.current_file), *(str(p) for p, _image in self.extra_frames)],
            "frames_summed": len(self.extra_frames) + 1,
            "enhancement": settings.to_record(),
            "invalid_pixels_masked": int(invalid.sum()),
            "user_mask_included": self.current_mask is not None,
        }
        (bridge / f"{stem}.pyfai_calib_image.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        self.current_calib_edf_path = path
        return path

    def _launch_calib2(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Load an HDF5 file before launching pyFAI-calib2.")
            return
        try:
            calib_edf = self._export_calibration_edf()  # always matches the current settings
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Failed to prepare the calib2 image: {exc}")
            return
        self.edf_path_label.setText(str(calib_edf))
        mask_path = self.current_calib_mask_path
        try:
            self._calib2_process = launch_pyfai_calib2(
                edf_path=calib_edf,
                calibrant=self.calibrant_edit.text().strip() or "AgBh",
                detector_name=self.current_metadata.get("detector_name"),
                energy_kev=self._metadata_float("mono_energy_keV"),
                distance_m=self._metadata_distance_m(),
                mask_path=mask_path,
            )
        except Exception as exc:
            self.status_label.setText(f"Failed to launch pyFAI-calib2: {exc}")
            return
        settings = self.ring_enhancement()
        how = (
            f"enhanced (smoothing {settings.smooth_px:g} px, background {settings.background_px:g} px, {settings.compression})"
            if settings.enabled
            else "raw"
        )
        self.status_label.setText(
            f"pyFAI-calib2 launched on the {how} image of {len(self.extra_frames) + 1} frame(s), "
            f"detector gaps masked. Save the .poni from pyFAI, then load it here."
        )

    # -- pyFAI-calib2 inside this window ---------------------------------------
    def _ensure_calib2(self) -> EmbeddedCalib2 | None:
        if self.embedded_calib2 is None:
            try:
                widget = EmbeddedCalib2()
            except Exception as exc:  # noqa: BLE001  pyFAI GUI missing or changed
                self.calib2_error_label.setText(
                    f"pyFAI-calib2 could not run inside this window ({exc}). Use the separate pyFAI-calib2 below."
                )
                self.calib2_error_label.show()
                return None
            widget.geometryChanged.connect(self._calib2_geometry_changed)
            self.embedded_calib2 = widget
            self.view_stack.addWidget(widget)
        return self.embedded_calib2

    def _calib2_mask(self, invalid: np.ndarray) -> np.ndarray:
        mask = invalid.copy()
        if self.current_mask is not None and self.current_mask.shape == mask.shape:
            mask |= self.current_mask.astype(bool)
        return mask

    def _show_calib2(self) -> bool:
        """Send the Prepare image and settings to calib2 when they changed, then show it."""
        widget = self._ensure_calib2()
        if widget is None or self.current_image is None or self.current_file is None:
            return False
        mask = self.current_mask
        image_key = (
            str(self.current_file),
            len(self.extra_frames),
            tuple(sorted(self.ring_enhancement().to_record().items())),
            None if mask is None else (mask.shape, int(np.count_nonzero(mask))),
        )
        settings_key = (self.calibrant_edit.text().strip(), round(float(self.start_distance_spin.value()), 3))
        if image_key != self._calib2_image_key or settings_key != self._calib2_settings_key:
            new_dataset = self._calib2_image_key is None or image_key[0] != self._calib2_image_key[0]
            send_image = new_dataset or image_key != self._calib2_image_key
            image = calib_mask = None
            if send_image:
                image, invalid = self.calibration_image()
                calib_mask = self._calib2_mask(invalid)
            settings = self.ring_enhancement()
            how = "enhanced" if settings.enabled else "raw"
            frames = len(self.extra_frames) + 1
            try:
                widget.set_inputs(
                    image=image,
                    mask=calib_mask,
                    detector_name=self.current_metadata.get("detector_name"),
                    calibrant_name=self.calibrant_edit.text().strip() or "AgBh",
                    energy_kev=self._metadata_float("mono_energy_keV"),
                    start_distance_m=self._metadata_distance_m(),
                    image_label=f"{self.current_file.name} ({frames} frame{'s' if frames > 1 else ''}, {how})",
                    new_dataset=new_dataset,
                )
            except Exception as exc:  # noqa: BLE001
                self.status_label.setText(f"Could not send the image to pyFAI-calib2: {exc}")
                return False
            self._calib2_image_key, self._calib2_settings_key = image_key, settings_key
            if new_dataset:
                self._poni_dirty = False
                self.fitted_geometry_label.setText("-  (pick rings, then fit the geometry)")
                self.status_label.setText(
                    f"pyFAI-calib2 has the {how} image of {frames} frame(s) with the detector gaps masked. "
                    "Pick rings, fit the geometry, then press Next."
                )
        self.view_stack.setCurrentWidget(widget)
        return True

    def _calib2_geometry_changed(self) -> None:
        widget = self.embedded_calib2
        values = widget.fitted_values() if widget is not None else None
        if values is None:
            self._poni_dirty = False
            return
        refined = widget.refined_fit()
        # Only a geometry from pressing Fit (or typed into calib2) is saved; not the initial guess.
        self._poni_dirty = refined is not None and values != self._saved_fit_values
        if refined is None:
            note = "initial guess from the peaks: press Fit in pyFAI-calib2"
        else:
            label, rms = refined
            note = "fitted" if label == "Fitted" else "entered in pyFAI-calib2"
            if rms is not None:
                note += f", rms {rms:.3g}"
            note += "; not saved yet" if self._poni_dirty else "; saved"
        self.fitted_geometry_label.setText(
            f"distance {values['dist'] * 1000:.1f} mm, PONI1 {values['poni1'] * 1000:.2f} mm, "
            f"PONI2 {values['poni2'] * 1000:.2f} mm, rot "
            + "/".join(f"{np.degrees(values[key]):.3f}" for key in ("rot1", "rot2", "rot3"))
            + f" deg ({note})"
        )
        self.fitted_geometry_label.setCursorPosition(0)  # long line: show the distance first
        self.fitted_geometry_label.setToolTip(self.fitted_geometry_label.text())

    def _default_poni_path(self) -> Path:
        assert self.current_file is not None
        return self._pyfai_bridge_dir() / f"{self.current_file.stem}.poni"

    def _save_fitted_poni_if_new(self) -> None:
        widget = self.embedded_calib2
        if widget is None or not self._poni_dirty or self.current_file is None or widget.refined_fit() is None:
            return
        self._write_fitted_poni(self._default_poni_path())

    def _write_fitted_poni(self, path: str | Path) -> bool:
        widget = self.embedded_calib2
        try:
            written = widget.write_poni(path, image_label=str(self.current_file))
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Failed to save the fitted PONI: {exc}")
            return False
        self._saved_fit_values = widget.fitted_values()
        self._poni_dirty = False
        self.load_poni_file(written)
        self._calib2_geometry_changed()  # label: saved
        self.status_label.setText(f"Saved the fitted geometry as {written} and loaded it. " + self.status_label.text())
        return True

    def _save_poni_as_dialog(self) -> None:
        widget = self.embedded_calib2
        if widget is None or not widget.has_fit() or self.current_file is None:
            self.status_label.setText("No fitted geometry yet: pick rings and fit the geometry in pyFAI-calib2 first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save PONI", str(self._default_poni_path()), "PONI file (*.poni)"
        )
        if path:
            if not path.lower().endswith(".poni"):
                path += ".poni"
            self._write_fitted_poni(path)

    # -- mask editor inside this window -----------------------------------------
    def _ensure_mask_editor(self) -> EmbeddedMaskEditor | None:
        if self.mask_editor is None:
            try:
                widget = EmbeddedMaskEditor()
            except Exception as exc:  # noqa: BLE001
                self.mask_editor_error_label.setText(
                    f"The mask editor could not run inside this window ({exc}). Use pyFAI-drawmask below."
                )
                self.mask_editor_error_label.show()
                return None
            widget.maskChanged.connect(self._mask_edited)
            self.mask_editor = widget
            self.view_stack.addWidget(widget)
        return self.mask_editor

    def _show_mask_editor(self) -> bool:
        widget = self._ensure_mask_editor()
        if widget is None or self.current_image is None:
            return False
        self._pushing_mask = True
        try:
            if self._mask_editor_file != self.current_file or self._mask_from_editor is not self.current_mask:
                invalid = invalid_pixel_mask(self.current_image)
                widget.set_image(
                    self.current_image,
                    invalid,
                    self._calib2_mask(invalid),
                    f"{self.current_file.name}: original frame",
                )
                self._mask_editor_file = self.current_file
                self._mask_from_editor = self.current_mask
            self.view_stack.setCurrentWidget(widget)
        finally:
            self._pushing_mask = False
        return True

    def _mask_edited(self) -> None:
        if self._pushing_mask or self.mask_editor is None:
            return
        mask = self.mask_editor.mask()
        if mask is None:
            return
        self.current_mask = mask
        self._mask_from_editor = mask
        self.current_mask_path = None
        self.mask_path_label.setText("drawn in this window (not saved yet)")
        self.mask_stats_label.setText(f"Mask pixels: {int(mask.sum())}")

    def _mask_replaced(self) -> None:
        """A mask loaded from file: show it in the editor if the Mask step is open."""
        if self._step == STEP_MASK:
            self._show_step_view(self._step)
        else:
            self._update_image_view()

    def closeEvent(self, event) -> None:  # noqa: N802  Qt name
        self._save_fitted_poni_if_new()
        if self.embedded_calib2 is not None:
            self.embedded_calib2.shutdown()
        super().closeEvent(event)

    def _load_poni_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load PONI", "", "PONI file (*.poni)")
        if path:
            self.load_poni_file(path)

    def load_poni_file(self, path: str | Path) -> None:
        self.current_poni_path = Path(path).expanduser().resolve()
        try:
            summary = load_poni_summary(self.current_poni_path)
        except Exception as exc:
            self.status_label.setText(f"Failed to load PONI: {exc}")
            return
        self.poni_path_label.setText(str(self.current_poni_path))
        self.poni_summary_label.setText(summary)
        message = "PONI loaded. You can now continue with mask authoring."
        try:
            distance_m = float(load_poni(str(self.current_poni_path)).dist)
        except Exception:  # noqa: BLE001
            distance_m = 0.0
        low_m = self.start_distance_spin.minimum() / 1000.0
        high_m = self.start_distance_spin.maximum() / 1000.0
        if not low_m <= distance_m <= high_m:
            if distance_m > 0:
                message += f" Distance {distance_m:.3f} m is outside {low_m:g}-{high_m:g} m: not kept as the start distance."
        elif self.current_image is not None:
            # Next calibration of this detector starts from here.
            remember_distance_m(self.current_metadata.get("detector_name"), distance_m)
            self._set_start_distance(distance_m, "last PONI for this detector")
            message += f" Start distance for {self.current_metadata.get('detector_name') or 'this detector'} set to {distance_m * 1000:.1f} mm."
        self.status_label.setText(message)

    def _export_mask_edf_bridge(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Load an HDF5 file before exporting a mask EDF bridge.")
            return
        path = self._default_mask_edf_path()
        export_image_as_edf(path, self.current_image, metadata=self.current_metadata)
        self.current_mask_edf_path = path
        self.status_label.setText(f"Exported mask EDF bridge to {path.name}.")

    def _launch_drawmask(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Load an HDF5 file before launching pyFAI-drawmask.")
            return
        if self.current_mask_edf_path is None or not self.current_mask_edf_path.exists():
            self._export_mask_edf_bridge()
        try:
            self._drawmask_process = launch_pyfai_drawmask(self.current_mask_edf_path)
        except Exception as exc:
            self.status_label.setText(f"Failed to launch pyFAI-drawmask: {exc}")
            return
        self.status_label.setText(
            f"pyFAI-drawmask launched on {self.current_mask_edf_path.name}. Save the mask EDF in pyFAI, then import it here."
        )

    def _launch_integrate(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Load an HDF5 file before launching pyFAI-integrate.")
            return
        if self.current_edf_path is None or not self.current_edf_path.exists():
            self._export_current_edf()
        mask_path = None
        integrate_mask = self._analysis_mask()
        if integrate_mask is not None:
            mask_path = self._pyfai_bridge_dir() / f"{self.current_file.stem}.pyfai_integrate_mask.edf"
            export_mask_as_edf(mask_path, integrate_mask)
        config_path = self._default_integrate_config_path()
        output_dir = Path(self.integrate_output_dir_edit.text().strip()).expanduser() if self.integrate_output_dir_edit.text().strip() else self._default_integrate_output_dir()
        try:
            self.current_integrate_config_path = write_pyfai_integrate_config(
                config_path,
                poni_path=self.current_poni_path if self.current_poni_path and self.current_poni_path.exists() else None,
                mask_path=mask_path,
                npt=self.integrate_npt_spin.value(),
                unit=self.integrate_unit_edit.text().strip() or "q_A^-1",
                h5_metadata=self.current_metadata,
                image_shape=tuple(int(part) for part in self.current_image.shape),
                azimuth_range=self._azimuth_range(),
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            self.current_integrate_output_dir = output_dir
            self._integrate_process = launch_pyfai_integrate(
                edf_path=self.current_edf_path,
                config_path=self.current_integrate_config_path,
                output_dir=output_dir,
            )
        except Exception as exc:
            self.status_label.setText(f"Failed to launch pyFAI-integrate: {exc}")
            return
        self.integrate_config_label.setText(str(self.current_integrate_config_path))
        self.integrate_output_label.setText(str(output_dir))
        self.status_label.setText(
            f"pyFAI-integrate launched on {self.current_edf_path.name} with HDF5 metadata"
            f"{' and loaded PONI' if self.current_poni_path else ''} linked."
        )

    def _integrate_current_image(self) -> None:
        if self.current_image is None:
            self.status_label.setText("Load an HDF5 file before integrating.")
            return
        if self.current_poni_path is None or not self.current_poni_path.exists():
            self.status_label.setText("Load a calibrated PONI before native radial integration.")
            return
        mask = self._analysis_mask()
        try:
            ai = load_poni(str(self.current_poni_path))
            variance = np.abs(np.asarray(self.current_image, dtype=np.float32))
            result = ai.integrate1d(
                self.current_image,
                self.integrate_npt_spin.value(),
                mask=mask,
                unit=self.integrate_unit_edit.text().strip() or "q_A^-1",
                variance=variance,
                error_model="poisson",
                azimuth_range=self._azimuth_range(),
            )
            q = np.asarray(result.radial, dtype=float)
            intensity = np.asarray(result.intensity, dtype=float)
            sigma = np.asarray(getattr(result, "sigma", np.full_like(intensity, np.nan)), dtype=float)
        except Exception as exc:
            self.status_label.setText(f"Failed to integrate current image: {exc}")
            return
        self.current_radial_curve = (q, intensity, sigma)
        self.image_ax.clear()
        keep = np.isfinite(q) & np.isfinite(intensity)
        self.image_ax.plot(q[keep], intensity[keep], lw=1.2)
        self.image_ax.set_title("Radial Integration Preview")
        self.image_ax.set_xlabel(self.integrate_unit_edit.text().strip() or "q_A^-1")
        self.image_ax.set_ylabel("I(q)")
        self.image_ax.set_yscale("log")
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.status_label.setText(f"Integrated current image: {np.count_nonzero(keep)} q bins.")

    def _save_current_radial_curve(self) -> None:
        if self.current_radial_curve is None:
            self.status_label.setText("Integrate the current image before saving I(q).")
            return
        start = str(self._pyfai_bridge_dir() / f"{self.current_file.stem}_radial.dat") if self.current_file else ""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save radial I(q)", start, "DAT files (*.dat);;Text files (*.txt);;All files (*)")
        if not path:
            return
        q, intensity, sigma = self.current_radial_curve
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        header = "\n".join(
            [
                "FrameByFrame-ASWAXS pyFAI radial integration preview",
                f"source_h5={self.current_file}",
                f"poni={self.current_poni_path}",
                f"unit={self.integrate_unit_edit.text().strip() or 'q_A^-1'}",
                f"azimuth_range_deg={self._azimuth_range()}",
                "columns=q I sigma_I",
            ]
        )
        np.savetxt(output, np.column_stack([q, intensity, sigma]), header=header, comments="#")
        self.status_label.setText(f"Saved radial I(q) to {output}.")

    def _azimuth_range(self) -> tuple[float, float] | None:
        lower = float(self.azimuth_min_spin.value())
        upper = float(self.azimuth_max_spin.value())
        if lower <= -180.0 and upper >= 180.0:
            return None
        if lower >= upper:
            raise ValueError("Azimuth min must be smaller than azimuth max.")
        return lower, upper

    def _import_mask_edf_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import pyFAI Mask EDF", "", "EDF files (*.edf)")
        if not path:
            return
        try:
            mask = load_mask_from_edf(path)
        except Exception as exc:
            self.status_label.setText(f"Failed to import mask EDF: {exc}")
            return
        self.current_mask = mask
        self.current_mask_path = Path(path).expanduser().resolve()
        self.mask_path_label.setText(str(self.current_mask_path))
        self.mask_stats_label.setText(f"Mask pixels: {int(mask.sum())}")
        self._mask_replaced()
        self.status_label.setText("Imported mask EDF.")

    def _save_mask_dialog(self) -> None:
        if self.current_mask is None:
            self.status_label.setText("Draw, import or load a mask before saving it.")
            return
        start = str(self._pyfai_bridge_dir() / f"{self.current_file.stem}_mask.npy") if self.current_file else ""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Mask", start, "NumPy mask (*.npy)")
        if not path:
            return
        save_mask(path, self.current_mask)
        self.current_mask_path = Path(path).expanduser().resolve()
        self.mask_path_label.setText(str(self.current_mask_path))
        self.status_label.setText(f"Saved mask to {path}.")

    def _load_mask_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load Mask", "", "NumPy mask (*.npy)")
        if not path:
            return
        try:
            mask = load_mask(path)
        except Exception as exc:
            self.status_label.setText(f"Failed to load mask: {exc}")
            return
        self.current_mask = mask
        self.current_mask_path = Path(path).expanduser().resolve()
        self.mask_path_label.setText(str(self.current_mask_path))
        self.mask_stats_label.setText(f"Mask pixels: {int(mask.sum())}")
        self._mask_replaced()
        self.status_label.setText("Mask loaded.")

    def _update_image_view(self) -> None:
        self.image_ax.clear()
        if self.current_image is None:
            self.canvas.draw_idle()
            return
        show_calib = self.preview_enhanced_check.isChecked() and self.tabs.currentIndex() == STEP_PREPARE
        if show_calib:
            image, invalid = self.calibration_image()
            shown = np.where(invalid, np.nan, image)
            title = "Image for pyFAI-calib2" + (" (enhanced)" if self.enhance_box.isChecked() else " (raw)")
            if self.extra_frames:
                title += f", {len(self.extra_frames) + 1} frames summed"
        else:
            invalid = invalid_pixel_mask(self.current_image)
            shown = np.where(invalid, np.nan, self.current_image)
            title = "Detector View"
        low, high = display_limits(shown, invalid)
        self.image_ax.imshow(shown, cmap="magma", origin="lower", vmin=low, vmax=high)
        if self.current_mask is not None:
            overlay = np.ma.masked_where(~self.current_mask.astype(bool), self.current_mask)
            self.image_ax.imshow(overlay, cmap="cool", origin="lower", alpha=0.35)
        self.image_ax.set_title(title)
        self.image_ax.set_xlabel("column")
        self.image_ax.set_ylabel("row")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _metadata_float(self, key: str) -> float | None:
        value = self.current_metadata.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _metadata_distance_m(self) -> float | None:
        distance_m = self._metadata_float("distance_m")
        if distance_m is not None:
            return distance_m
        distance_mm = self._metadata_float("distance_mm")
        if distance_mm is None:
            return None
        return distance_mm * 1e-3


def run_app(initial_path: str | None = None) -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PreprocessingWindow(initial_path=initial_path)
    window.show()
    return app.exec()
