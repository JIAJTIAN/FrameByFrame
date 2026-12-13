"""pyFAI setup: pyFAI-calib2's own steps, fed from FrameByFrame HDF5 frames.

The steps are calib2's: Experiment settings, Mask, Peak picking, Geometry
fitting, Cake & integration; masks and PONI files are saved with calib2's own
buttons. The side panel only does what calib2 cannot (read the HDF5 frames, sum
them, enhance the rings) and shows everything passed to calib2 and back.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from aswaxs_live.app.qt_runtime import suppress_glx_warning

suppress_glx_warning()

from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets

import numpy as np
from pyFAI import load as load_poni

from aswaxs_live.app.theme import apply_tool_theme, fit_window_to_available_screen

from aswaxs_live.paths import settings_file

from .embedded import CALIB2_TASK_TITLES, EmbeddedCalib2
from .io_utils import DEFAULT_DATASET_PATH, load_hdf5_image, typical_distance_m
from .ring_enhance import RingEnhancement, enhance_rings, invalid_pixel_mask, sum_frames


SETUP_SETTINGS_NAME = "pyfai_setup_settings.json"
# Distances outside this are not kept as the next start distance (a failed fit, a typo).
START_DISTANCE_RANGE_MM = (10.0, 20000.0)


def _read_setup_settings() -> dict:
    try:
        data = json.loads(settings_file(SETUP_SETTINGS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def remembered_distance_m(detector_name: object) -> float | None:
    """Distance of the last PONI saved for this detector, if any."""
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


def _info_label() -> QtWidgets.QLabel:
    label = QtWidgets.QLabel("-")
    label.setWordWrap(True)
    label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
    # A long path cannot wrap; let it be cut at the panel edge (full text in the tooltip)
    # instead of widening the panel past its scroll area.
    label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
    return label


def _path_text(path: str | Path) -> str:
    path = Path(path)
    return f"{path.name}\n{path.parent}"


class PreprocessingWindow(QtWidgets.QMainWindow):
    """pyFAI-calib2 inside our window, with the HDF5 input and a transfer summary beside it."""

    def __init__(self, initial_path: str | None = None):
        super().__init__()
        self.setWindowTitle("FrameByFrame-ASWAXS pyFAI Setup")
        self.current_file: Path | None = None
        self.current_image: np.ndarray | None = None
        self.current_dataset_path = DEFAULT_DATASET_PATH
        self.current_metadata: dict[str, object] = {}
        # Extra calibrant frames summed with the loaded one for ring picking only.
        self.extra_frames: list[tuple[Path, np.ndarray]] = []
        self._enhanced_cache: tuple[tuple, np.ndarray, np.ndarray] | None = None
        self._distance_source = "-"
        self._sent_start_distance_m: float | None = None
        self._remembered_poni: Path | None = None
        self._remembered_note = ""
        self.embedded_calib2: EmbeddedCalib2 | None = None
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)  # after calib2 finishes its own update
        self._refresh_timer.timeout.connect(self.refresh_transfer)

        self._build_ui()
        self._build_menus()
        apply_tool_theme(self)
        fit_window_to_available_screen(self, (1680, 1020), minimum=(1000, 680))
        self.refresh_transfer()
        if initial_path:
            self.load_hdf5_file(initial_path)

    # -- layout -----------------------------------------------------------------
    def _build_ui(self) -> None:
        self.main_splitter = QtWidgets.QSplitter()
        self.setCentralWidget(self.main_splitter)

        side = QtWidgets.QScrollArea()
        side.setWidgetResizable(True)
        side.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.setMinimumWidth(330)
        side.setMaximumWidth(430)
        content = QtWidgets.QWidget()
        self.side_layout = QtWidgets.QVBoxLayout(content)
        self.side_layout.setContentsMargins(8, 8, 8, 8)
        self.side_layout.setSpacing(8)
        side.setWidget(content)
        self.side_panel = side
        self.main_splitter.addWidget(side)

        self._build_input_group()
        self._build_sent_group()
        self._build_returned_group()
        self.side_layout.addStretch(1)
        self.status_label = QtWidgets.QLabel("Open a calibrant HDF5 file to begin.")
        self.status_label.setObjectName("ToolStatus")
        self.status_label.setWordWrap(True)
        self.side_layout.addWidget(self.status_label)

        try:
            self.embedded_calib2 = EmbeddedCalib2()
        except Exception as exc:  # noqa: BLE001  pyFAI GUI missing or changed
            message = QtWidgets.QLabel(
                f"pyFAI-calib2 could not run inside this window:\n{exc}\n\n"
                "Check the pyFAI / silx installation (silx must run on PySide6)."
            )
            message.setWordWrap(True)
            message.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.calib2_error = str(exc)
            self.main_splitter.addWidget(message)
        else:
            self.calib2_error = ""
            self.embedded_calib2.changed.connect(self._schedule_refresh)
            self.main_splitter.addWidget(self.embedded_calib2)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([370, 1300])

    def _build_input_group(self) -> None:
        box = QtWidgets.QGroupBox("Calibrant frames (HDF5)")
        layout = QtWidgets.QVBoxLayout(box)
        open_button = QtWidgets.QPushButton("Open HDF5 File...")
        open_button.setObjectName("PrimaryActionButton")
        open_button.setMinimumHeight(30)
        open_button.clicked.connect(self._browse_hdf5)
        layout.addWidget(open_button)

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.file_label = _info_label()
        form.addRow("File", self.file_label)
        frames_row = QtWidgets.QWidget()
        frames_layout = QtWidgets.QHBoxLayout(frames_row)
        frames_layout.setContentsMargins(0, 0, 0, 0)
        self.frames_label = QtWidgets.QLabel("1 frame")
        self.add_frames_button = QtWidgets.QPushButton("Add...")
        self.add_frames_button.setToolTip("Sum more exposures of the same calibrant: more counts in the weak rings.")
        self.add_frames_button.clicked.connect(self._browse_extra_frames)
        clear_frames = QtWidgets.QPushButton("Clear")
        clear_frames.clicked.connect(self._clear_extra_frames)
        frames_layout.addWidget(self.frames_label, 1)
        frames_layout.addWidget(self.add_frames_button)
        frames_layout.addWidget(clear_frames)
        form.addRow("Frames", frames_row)

        self.start_distance_spin = QtWidgets.QDoubleSpinBox()
        self.start_distance_spin.setRange(*START_DISTANCE_RANGE_MM)
        self.start_distance_spin.setDecimals(1)
        self.start_distance_spin.setSingleStep(10.0)
        self.start_distance_spin.setSuffix(" mm")
        self.start_distance_spin.setValue(typical_distance_m(None) * 1000.0)
        self.start_distance_spin.setToolTip(
            "Sample-detector distance pyFAI-calib2 starts from. A guess far off (several times) makes calib2\n"
            "assign the wrong rings. Filled from the last PONI saved for this detector, otherwise a typical\n"
            "value (WAXS Eig1M 1200 mm, SAXS Pil300K 3550 mm). The WAXS stage readback WD_Z is not the distance."
        )
        self.start_distance_spin.valueChanged.connect(self._start_distance_edited)
        form.addRow("Start distance", self.start_distance_spin)
        layout.addLayout(form)

        enhance = self.enhance_box = QtWidgets.QGroupBox("Enhance rings for peak picking")
        enhance.setCheckable(True)
        enhance.setChecked(True)
        enhance.setToolTip(
            "pyFAI-calib2 picks a ring as connected pixels brighter than a blurred copy of the image.\n"
            "In a noisy, count-starved frame those pixels break into specks, so it cannot follow a ring\n"
            "your eye sees. Smoothing and background removal join them into a band again.\n"
            "Ring positions are kept. The Mask step always shows the original frame."
        )
        enhance_form = QtWidgets.QFormLayout(enhance)
        defaults = RingEnhancement()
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
        enhance_form.addRow("Smoothing", self.smooth_spin)
        enhance_form.addRow("Background", self.background_spin)
        enhance_form.addRow("Intensity", self.compression_combo)
        enhance_form.addRow("", self.hot_pixel_check)
        layout.addWidget(enhance)
        enhance.toggled.connect(self._enhancement_changed)
        self.smooth_spin.valueChanged.connect(self._enhancement_changed)
        self.background_spin.valueChanged.connect(self._enhancement_changed)
        self.compression_combo.currentIndexChanged.connect(self._enhancement_changed)
        self.hot_pixel_check.toggled.connect(self._enhancement_changed)
        self.side_layout.addWidget(box)

    def _transfer_group(self, title: str, rows: list[tuple[str, str]]) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox(title)
        form = QtWidgets.QFormLayout(box)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        for attribute, label in rows:
            field = _info_label()
            setattr(self, attribute, field)
            form.addRow(label, field)
        self.side_layout.addWidget(box)
        return box

    def _build_sent_group(self) -> None:
        self.sent_box = self._transfer_group(
            "Sent to pyFAI-calib2",
            [
                ("sent_image_label", "Peak-picking image"),
                ("sent_mask_image_label", "Mask step image"),
                ("sent_detector_label", "Detector"),
                ("sent_energy_label", "Energy"),
                ("sent_calibrant_label", "Calibrant"),
                ("sent_distance_label", "Start distance"),
                ("sent_gap_label", "Detector gaps"),
            ],
        )

    def _build_returned_group(self) -> None:
        self.returned_box = self._transfer_group(
            "From pyFAI-calib2",
            [
                ("returned_mask_label", "Mask"),
                ("returned_peaks_label", "Peaks"),
                ("returned_geometry_label", "Geometry"),
                ("returned_poni_label", "PONI file"),
            ],
        )

    def _build_menus(self) -> None:
        file_menu = self.file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open HDF5...", self._browse_hdf5, QtGui.QKeySequence.StandardKey.Open)
        file_menu.addAction("HDF5 Dataset Path...", self._edit_dataset_path)
        file_menu.addSeparator()
        file_menu.addAction("Close", self.close, QtGui.QKeySequence.StandardKey.Close)
        view_menu = self.view_menu = self.menuBar().addMenu("View")
        for index, title in enumerate(CALIB2_TASK_TITLES):
            view_menu.addAction(f"{index + 1}. {title}", lambda _checked=False, row=index: self.go_to_step(row))

    def go_to_step(self, row: int) -> None:
        if self.embedded_calib2 is not None:
            self.embedded_calib2.go_to_task(row)

    def _edit_dataset_path(self) -> None:
        value, accepted = QtWidgets.QInputDialog.getText(
            self, "HDF5 Dataset Path", "Image dataset path", text=self.current_dataset_path or DEFAULT_DATASET_PATH
        )
        if accepted and value.strip():
            self.current_dataset_path = value.strip()
            self.status_label.setText(f"HDF5 image dataset: {self.current_dataset_path}")

    # -- input: HDF5 frames -------------------------------------------------------
    def _browse_hdf5(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open HDF5", "", "HDF5 files (*.h5 *.hdf5)")
        if path:
            self.load_hdf5_file(path)

    def load_hdf5_file(self, path: str | Path) -> None:
        try:
            loaded = load_hdf5_image(path, dataset_path=self.current_dataset_path or DEFAULT_DATASET_PATH)
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Failed to load HDF5: {exc}")
            return
        self.current_file = loaded.path
        self.current_image = loaded.image
        self.current_dataset_path = loaded.dataset_path
        self.current_metadata = loaded.metadata
        self.extra_frames = []
        self._enhanced_cache = None
        self._remembered_poni = None
        self.file_label.setText(f"{loaded.path.name}\n{loaded.path.parent}")
        self.file_label.setToolTip(str(loaded.path))
        self._update_frames_label()

        remembered = remembered_distance_m(loaded.metadata.get("detector_name"))
        if remembered is not None:
            distance_m, self._distance_source = remembered, "last PONI saved for this detector"
        else:
            distance_m = float(loaded.metadata.get("distance_m") or typical_distance_m(loaded.metadata.get("detector_name")))
            self._distance_source = "typical for this detector"
        self.start_distance_spin.blockSignals(True)
        self.start_distance_spin.setValue(distance_m * 1000.0)
        self.start_distance_spin.blockSignals(False)
        self._sent_start_distance_m = self.start_distance_m()

        widget = self.embedded_calib2
        if widget is not None:
            image, invalid = self.calibration_image()
            try:
                widget.set_dataset(
                    calib_image=image,
                    calib_label=self._calib_image_label(),
                    mask_image=self.current_image,
                    mask_label=f"{loaded.path.name} (original frame)",
                    gap_mask=invalid_pixel_mask(self.current_image),
                    detector_name=loaded.metadata.get("detector_name"),
                    energy_kev=self._metadata_float("mono_energy_keV"),
                    start_distance_m=self._sent_start_distance_m,
                )
            except Exception as exc:  # noqa: BLE001
                self.status_label.setText(f"Could not send the frame to pyFAI-calib2: {exc}")
                return
        self.refresh_transfer()
        self.status_label.setText(
            "Sent to pyFAI-calib2. Work through its steps on the right; save the mask in its Mask step "
            "and the PONI in Cake & integration."
        )

    def start_distance_m(self) -> float:
        return float(self.start_distance_spin.value()) / 1000.0

    def _start_distance_edited(self, _value_mm: float) -> None:
        self._distance_source = "entered"
        widget = self.embedded_calib2
        if widget is not None and self.current_image is not None:
            if widget.set_start_distance(self.start_distance_m()):
                self._sent_start_distance_m = self.start_distance_m()
            else:
                self.status_label.setText(
                    "calib2 already has a geometry: the start distance is used for the next file. "
                    "Change the distance in calib2's Geometry fitting step instead."
                )
        self.refresh_transfer()

    def ring_enhancement(self) -> RingEnhancement:
        return RingEnhancement(
            enabled=self.enhance_box.isChecked(),
            smooth_px=float(self.smooth_spin.value()),
            background_px=float(self.background_spin.value()),
            compression=str(self.compression_combo.currentData() or "sqrt"),
            hot_pixel_filter=self.hot_pixel_check.isChecked(),
        )

    def calibration_image(self) -> tuple[np.ndarray, np.ndarray]:
        """(image for ring picking, invalid-pixel mask): summed frames, enhanced when enabled."""
        assert self.current_image is not None
        settings = self.ring_enhancement()
        key = (len(self.extra_frames), tuple(sorted(settings.to_record().items())))
        if self._enhanced_cache is not None and self._enhanced_cache[0] == key:
            return self._enhanced_cache[1], self._enhanced_cache[2]
        summed, invalid = sum_frames([self.current_image, *(image for _path, image in self.extra_frames)])
        image = enhance_rings(summed, invalid, settings)
        self._enhanced_cache = (key, image, invalid)
        return image, invalid

    def _calib_image_label(self) -> str:
        frames = len(self.extra_frames) + 1
        how = "enhanced" if self.ring_enhancement().enabled else "raw"
        name = self.current_file.name if self.current_file is not None else "-"
        return f"{name} ({frames} frame{'s' if frames > 1 else ''} summed, {how})" if frames > 1 else f"{name} ({how})"

    def _send_calib_image(self) -> None:
        """Other frames or enhancement: replace the ring-picking image; peaks and mask stay."""
        if self.current_image is None or self.embedded_calib2 is None:
            return
        image, _invalid = self.calibration_image()
        self.embedded_calib2.set_calib_image(image, self._calib_image_label())
        self.refresh_transfer()

    def _enhancement_changed(self, *_args) -> None:
        self._send_calib_image()

    def _browse_extra_frames(self) -> None:
        if self.current_image is None or self.current_file is None:
            self.status_label.setText("Open an HDF5 file before adding frames.")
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
        known = {self.current_file.resolve(), *(path.resolve() for path, _image in self.extra_frames)}
        added, problems = 0, []
        for path in paths:
            resolved = Path(path).expanduser().resolve()
            if resolved in known:
                continue
            try:
                image = load_hdf5_image(resolved, dataset_path=self.current_dataset_path).image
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
        message = f"Added {added} frame(s); {len(self.extra_frames) + 1} summed for peak picking."
        if problems:
            message += " Skipped: " + "; ".join(problems)
        self.status_label.setText(message)

    def _clear_extra_frames(self) -> None:
        self.extra_frames = []
        self._frames_changed()

    def _frames_changed(self) -> None:
        self._enhanced_cache = None
        self._update_frames_label()
        self._send_calib_image()

    def _update_frames_label(self) -> None:
        count = len(self.extra_frames) + 1
        self.frames_label.setText("1 frame" if count == 1 else f"{count} frames summed")
        self.frames_label.setToolTip(
            "\n".join(str(path) for path in [self.current_file, *(p for p, _i in self.extra_frames)] if path)
        )

    def _metadata_float(self, key: str) -> float | None:
        try:
            value = float(self.current_metadata.get(key))
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    # -- transfer summary ---------------------------------------------------------
    def _schedule_refresh(self) -> None:
        self._refresh_timer.start()

    def refresh_transfer(self) -> None:
        """Show what calib2 holds now: what we sent, and what came back from its steps."""
        widget = self.embedded_calib2
        if widget is None or self.current_image is None:
            for field in self._info_fields():
                field.setText("-")
            if self.calib2_error:
                self.status_label.setText(f"pyFAI-calib2 is not available: {self.calib2_error}")
            return
        own_images = widget.using_our_images()
        self.sent_image_label.setText(
            widget.calib_image_label() if own_images else f"replaced in calib2: {widget.image_label()}"
        )
        self.sent_mask_image_label.setText(
            f"{self.current_file.name}, original frame (no summing, no enhancement)" if own_images else "-"
        )
        self.sent_detector_label.setText(widget.detector_text())
        wavelength = widget.wavelength_m()
        energy = self._metadata_float("mono_energy_keV")
        if wavelength:
            text = f"{12.398419843320026 / (wavelength * 1e10):.4f} keV ({wavelength * 1e10:.5f} A)"
            if energy is None:
                text += " - no Mono_Energy in the file, set in calib2"
            self.sent_energy_label.setText(text)
        else:
            self.sent_energy_label.setText("not set: enter the energy in calib2's Experiment settings")
        self.sent_calibrant_label.setText(widget.calibrant_name() or "not set: choose it in calib2")
        distance = self._sent_start_distance_m
        self.sent_distance_label.setText(
            "-" if distance is None else f"{distance * 1000:.1f} mm ({self._distance_source})"
        )
        gaps = int(np.count_nonzero(invalid_pixel_mask(self.current_image)))
        self.sent_gap_label.setText(f"{gaps:,} pixels masked (gaps, overflow)")

        state = widget.mask_state()
        if state is None:
            self.returned_mask_label.setText("-")
        else:
            drawn = max(0, state.masked - state.gap_pixels)
            text = f"{state.masked:,} pixels masked ({drawn:,} beyond the detector gaps)"
            if state.filename and state.saved:
                text += f"\nsaved: {_path_text(state.filename)}"
            elif state.filename:
                text += f"\nchanged since {Path(state.filename).name}: save it again in the Mask step"
            else:
                text += "\nnot saved: save it in the Mask step (.msk)"
            self.returned_mask_label.setText(text)

        rings = widget.peak_rings()
        if rings:
            points = sum(count for _ring, count in rings)
            numbers = ", ".join(str(ring) for ring, _count in sorted(rings))
            self.returned_peaks_label.setText(f"{len(rings)} ring(s), {points:,} points (rings {numbers})")
        else:
            self.returned_peaks_label.setText("none picked yet")

        values = widget.fitted_values()
        if values is None:
            self.returned_geometry_label.setText("none yet")
        else:
            refined = widget.refined_fit()
            if refined is None:
                note = "initial guess from the peaks: press Fit"
            else:
                label, rms = refined
                note = "fitted" if label == "Fitted" else "entered in calib2"
                if rms is not None:
                    note += f", rms {rms:.3g} rad"
            self.returned_geometry_label.setText(
                f"distance {values['dist'] * 1000:.2f} mm\n"
                f"PONI1 {values['poni1'] * 1000:.3f} mm, PONI2 {values['poni2'] * 1000:.3f} mm\n"
                "rot1/2/3 " + " / ".join(f"{np.degrees(values[key]):.3f}" for key in ("rot1", "rot2", "rot3"))
                + f" deg\n({note})"
            )

        poni = widget.saved_poni()
        if poni is None:
            self.returned_poni_label.setText("not saved: Save as PONI in Cake & integration")
        else:
            self.returned_poni_label.setText(_path_text(poni) + self._remember_poni_distance(poni))
        for field in self._info_fields():
            field.setToolTip(field.text())

    def _info_fields(self) -> tuple[QtWidgets.QLabel, ...]:
        return (
            self.sent_image_label, self.sent_mask_image_label, self.sent_detector_label, self.sent_energy_label,
            self.sent_calibrant_label, self.sent_distance_label, self.sent_gap_label,
            self.returned_mask_label, self.returned_peaks_label, self.returned_geometry_label,
            self.returned_poni_label,
        )

    def _remember_poni_distance(self, poni: Path) -> str:
        """The next calibration of this detector starts from the saved PONI's distance."""
        if poni == self._remembered_poni:
            return self._remembered_note
        self._remembered_poni = poni
        detector = self.current_metadata.get("detector_name")
        try:
            distance_m = float(load_poni(str(poni)).dist)
        except Exception:  # noqa: BLE001
            self._remembered_note = ""
            return ""
        low, high = (value / 1000.0 for value in START_DISTANCE_RANGE_MM)
        if low <= distance_m <= high:
            remember_distance_m(detector, distance_m)
            self._remembered_note = f"\nnext {detector or 'calibration'} starts from {distance_m * 1000:.1f} mm"
        else:
            self._remembered_note = f"\ndistance {distance_m:.3f} m outside {low:g}-{high:g} m: not kept as a start"
        return self._remembered_note

    def closeEvent(self, event) -> None:  # noqa: N802  Qt name
        if self.embedded_calib2 is not None:
            self.embedded_calib2.shutdown()
        super().closeEvent(event)

    def changeEvent(self, event) -> None:  # noqa: N802  Qt name
        # With two setup windows open, the active one owns calib2's context (file dialogs).
        if event.type() == QtCore.QEvent.Type.ActivationChange and self.isActiveWindow() and self.embedded_calib2 is not None:
            self.embedded_calib2.claim_context()
        super().changeEvent(event)


def run_app(initial_path: str | None = None) -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PreprocessingWindow(initial_path=initial_path)
    window.show()
    return app.exec()
