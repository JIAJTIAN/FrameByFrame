from __future__ import annotations

from pathlib import PureWindowsPath

import numpy as np
from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets, Signal, Slot
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from aswaxs_live.tools.iq_viewer.qc_widget import FrameStabilityWidget
from aswaxs_live.tools.iq_viewer.viewer import IQ_X_LABEL, IQ_Y_LABEL, PUBLICATION_COLORS

from .session import OnlineCurveRecord, OnlineCurveStore, curve_file_label, pair_key

DETECTOR_ORDER = {"Pil300K": 0, "Eig1M": 1}
DETECTOR_COLUMNS = {"Pil300K": 1, "Eig1M": 2}
DETECTOR_LABELS = {"Pil300K": "SAXS", "Eig1M": "WAXS"}
INDEX_ROLE = QtCore.Qt.ItemDataRole.UserRole
# Live redraws are coalesced: at most one redraw per interval, showing only the
# newest SAXS/WAXS pair and detector images. Drawing every frame would take
# longer than reducing it and the window would fall behind.
DISPLAY_INTERVAL_MS = 250


class OnlineAnalysisWorkspace(QtWidgets.QWidget):
    """Live curve catalog, detector images, and in-memory frame QC."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = OnlineCurveStore()
        # Detectors of the current mode; SAXS + WAXS until set_detectors() says otherwise.
        self._detectors: tuple[str, ...] = tuple(DETECTOR_COLUMNS)
        self._pending_row: int | None = None
        self._rows: dict[str, int] = {}
        self._failed: dict[tuple[str, str], tuple[str, str]] = {}
        self._pending_images: dict[str, tuple[np.ndarray, str]] = {}
        self._image_artists: dict[str, object] = {}
        self._display_timer = QtCore.QTimer(self)
        self._display_timer.setSingleShot(True)
        self._display_timer.setInterval(DISPLAY_INTERVAL_MS)
        self._display_timer.timeout.connect(self.flush_display)
        # True while the live view changes the selection itself, so that only a
        # selection made by the user pauses Follow Latest.
        self._live_selecting = False
        self._build_ui()
        self.curve_table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        self.tabs.currentChanged.connect(lambda _index: self.flush_display())

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        view_bar = QtWidgets.QHBoxLayout()
        self.browser_button = QtWidgets.QToolButton()
        self.browser_button.setText("Curve Browser")
        self.browser_button.setCheckable(True)
        self.browser_button.setChecked(True)
        self.browser_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.browser_button.setArrowType(QtCore.Qt.ArrowType.DownArrow)
        self.browser_button.toggled.connect(self._set_browser_visible)
        view_bar.addWidget(self.browser_button)
        self.follow_button = QtWidgets.QToolButton()
        self.follow_button.setText("Follow Latest")
        self.follow_button.setCheckable(True)
        self.follow_button.setChecked(True)
        self.follow_button.setToolTip(
            "On: the plot shows each newest SAXS/WAXS pair as it is reduced.\n"
            "Selecting rows or plotting your own selection turns it off, so your plot stays; "
            "turn it on again to go back to the live view."
        )
        self.follow_button.toggled.connect(self._follow_toggled)
        view_bar.addWidget(self.follow_button)
        view_bar.addStretch(1)
        root.addLayout(view_bar)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(self.splitter, 1)

        self.list_panel = QtWidgets.QWidget()
        self.list_panel.setMinimumWidth(220)
        self.list_panel.setMaximumWidth(340)
        list_layout = QtWidgets.QVBoxLayout(self.list_panel)
        list_layout.setContentsMargins(0, 0, 6, 0)
        list_layout.addWidget(QtWidgets.QLabel("Reduced files (one row per exposure)"))
        self.curve_table = QtWidgets.QTableWidget(0, 3)
        self.curve_table.setHorizontalHeaderLabels(["File", "SAXS", "WAXS"])
        self.curve_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.curve_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.curve_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.curve_table.setTextElideMode(QtCore.Qt.TextElideMode.ElideLeft)  # keep the changing end of the name
        self.curve_table.setWordWrap(False)
        self.curve_table.verticalHeader().setVisible(False)
        self.curve_table.verticalHeader().setDefaultSectionSize(20)
        header = self.curve_table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.curve_table.doubleClicked.connect(lambda _index: self.plot_selected(user=True))
        list_layout.addWidget(self.curve_table, 1)
        buttons = QtWidgets.QGridLayout()
        buttons.setSpacing(5)
        self.plot_button = QtWidgets.QPushButton("Plot Selected")
        self.plot_button.setObjectName("PrimaryActionButton")
        self.plot_button.setToolTip("Plot the SAXS and WAXS curves of the selected rows.")
        self.plot_button.clicked.connect(lambda _checked=False: self.plot_selected(user=True))
        self.qc_buttons: dict[str, QtWidgets.QPushButton] = {}
        for column, detector in enumerate(("Pil300K", "Eig1M")):
            button = QtWidgets.QPushButton(f"QC {DETECTOR_LABELS[detector]}")
            button.setToolTip(f"Frame-stability QC on the {DETECTOR_LABELS[detector]} ({detector}) curves of the selected rows.")
            button.clicked.connect(lambda _checked=False, name=detector: self.run_qc(name))
            self.qc_buttons[detector] = button
            buttons.addWidget(button, 1, column)
        buttons.addWidget(self.plot_button, 0, 0, 1, 2)
        list_layout.addLayout(buttons)
        self.selection_status = QtWidgets.QLabel("Waiting for reduced curves.")
        self.selection_status.setWordWrap(True)
        list_layout.addWidget(self.selection_status)
        self.splitter.addWidget(self.list_panel)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setMinimumWidth(0)
        self.tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Expanding)
        self.tabs.addTab(self._curve_page(), "I-q Curves")
        self.tabs.addTab(self._image_page(), "Detector Images")
        self.qc_widget = FrameStabilityWidget(self, show_file_controls=False, compact=True)
        self.qc_widget.setMinimumWidth(0)
        self.qc_widget.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Expanding)
        self.tabs.addTab(self.qc_widget, "Frame Stability QC")
        self.splitter.addWidget(self.tabs)
        self.splitter.setSizes([275, 1000])
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)

    @property
    def following(self) -> bool:
        return self.follow_button.isChecked()

    def set_following(self, follow: bool) -> None:
        self.follow_button.setChecked(follow)

    def _follow_toggled(self, follow: bool) -> None:
        if not follow:
            self.selection_status.setText(
                "Live view paused: your plot stays while new curves arrive. Turn on Follow Latest to resume."
            )
            return
        row = self._newest_complete_row()
        if row is not None:
            self._pending_row = row
            self.flush_display()
            self.curve_table.scrollToItem(self.curve_table.item(row, 0))
        else:
            self.selection_status.setText("Following the newest curves.")

    def _on_selection_changed(self, *_args: object) -> None:
        if not self._live_selecting and self.following and self.selected_rows():
            self.set_following(False)

    def _newest_complete_row(self) -> int | None:
        for row in range(self.curve_table.rowCount() - 1, -1, -1):
            if all(self._row_curve_index(row, detector) is not None for detector in self._detectors):
                return row
        return None

    def _set_browser_visible(self, visible: bool) -> None:
        self.list_panel.setVisible(visible)
        self.browser_button.setArrowType(QtCore.Qt.ArrowType.DownArrow if visible else QtCore.Qt.ArrowType.RightArrow)
        if visible:
            self.splitter.setSizes([275, max(700, self.splitter.width() - 275)])

    def _curve_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.curve_figure = Figure(figsize=(7, 6), dpi=100, facecolor="white")
        self.curve_canvas = FigureCanvas(self.curve_figure)
        self.curve_toolbar = NavigationToolbar(self.curve_canvas, self)
        self.curve_axis = self.curve_figure.add_subplot(111)
        self._style_iq_axis()
        layout.addWidget(self.curve_toolbar)
        layout.addWidget(self.curve_canvas, 1)
        return page

    def _image_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        self.image_views: dict[str, list[tuple[Figure, FigureCanvas, object]]] = {}
        layout.addWidget(self._detector_compare_page(), 1)
        return page

    def _detector_compare_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.image_figure = Figure(figsize=(11, 5.5), dpi=100, facecolor="white")
        self.image_canvas = FigureCanvas(self.image_figure)
        self._build_image_axes()
        layout.addWidget(NavigationToolbar(self.image_canvas, self))
        layout.addWidget(self.image_canvas, 1)
        return page

    def _build_image_axes(self) -> None:
        """One image panel per detector of the current mode."""
        self.image_figure.clear()
        self._image_artists.clear()
        self.image_views = {detector: [] for detector in DETECTOR_COLUMNS}
        axes = np.atleast_1d(self.image_figure.subplots(1, len(self._detectors)))
        for detector, axis in zip(self._detectors, axes):
            axis.set_title(f"{detector} / {DETECTOR_LABELS[detector]}")
            axis.set_axis_off()
            self.image_views[detector].append((self.image_figure, self.image_canvas, axis))
        self.image_canvas.draw_idle()

    @property
    def detectors(self) -> tuple[str, ...]:
        return self._detectors

    def set_detectors(self, detectors: tuple[str, ...]) -> None:
        """Show only *detectors* (SAXS + WAXS, or a single detector); clears the session's curves."""
        detectors = tuple(detector for detector in DETECTOR_COLUMNS if detector in detectors)
        if not detectors:
            raise ValueError("At least one of Pil300K / Eig1M is needed.")
        if detectors == self._detectors:
            return
        self._detectors = detectors
        self.store.clear()
        self._failed.clear()
        self._pending_row = None
        self._pending_images.clear()
        for detector, column in DETECTOR_COLUMNS.items():
            self.curve_table.setColumnHidden(column, detector not in detectors)
            self.qc_buttons[detector].setVisible(detector in detectors)
        names = " and ".join(DETECTOR_LABELS[detector] for detector in detectors)
        self.plot_button.setToolTip(f"Plot the {names} curves of the selected rows.")
        self._build_image_axes()
        self._rebuild_table()
        self.selection_status.setText("Waiting for reduced curves.")

    @Slot(str)
    def clear_detector(self, detector: str) -> None:
        """Drop *detector*'s curves when a new plan starts for it.

        Each detector gets its own plan-start message; clearing only that
        detector keeps a curve the other detector already reduced for the new
        plan, so the SAXS/WAXS pair plot is not emptied by the later message.
        """
        self.store.clear_detector(detector)
        self._failed = {key: value for key, value in self._failed.items() if key[1] != detector}
        self._pending_row = None  # rows are rebuilt below
        self._rebuild_table()
        self.set_following(True)  # the curves plotted by hand belonged to the old plan
        self.selection_status.setText(f"New plan started ({detector}) — waiting for reduced curves.")

    def _rebuild_table(self) -> None:
        self.curve_table.setRowCount(0)
        self._rows.clear()
        for index, record in enumerate(self.store.records):
            self._set_curve_cell(record, index)
        for (_key, detector), (path, reason) in self._failed.items():
            self._set_failed_cell(detector, path, reason)

    def _row_for(self, source_path: str) -> int:
        key = pair_key(source_path)
        row = self._rows.get(key)
        if row is None:
            row = self.curve_table.rowCount()
            self.curve_table.insertRow(row)
            self._rows[key] = row
            name = PureWindowsPath(source_path).name
            file_item = QtWidgets.QTableWidgetItem(name)
            file_item.setToolTip(name)
            self.curve_table.setItem(row, 0, file_item)
            for detector in self._detectors:
                column = DETECTOR_COLUMNS[detector]
                waiting = QtWidgets.QTableWidgetItem("waiting")
                waiting.setForeground(QtGui.QBrush(QtGui.QColor("#8a94a3")))
                waiting.setToolTip(f"{DETECTOR_LABELS[detector]} file not reduced yet")
                self.curve_table.setItem(row, column, waiting)
        return row

    def _set_curve_cell(self, record: OnlineCurveRecord, index: int) -> int:
        row = self._row_for(record.source_path)
        cell = QtWidgets.QTableWidgetItem("\u2713")
        cell.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        cell.setData(INDEX_ROLE, index)
        energy = f"\n{record.energy_kev:.4f} keV" if np.isfinite(record.energy_kev) else ""
        cell.setToolTip(f"{record.source_path}{energy}\nmonitor {record.monitor_value:g}")
        self.curve_table.setItem(row, DETECTOR_COLUMNS.get(record.detector, 1), cell)
        return row

    def _set_failed_cell(self, detector: str, path: str, reason: str) -> None:
        row = self._row_for(path)
        cell = QtWidgets.QTableWidgetItem("failed")
        cell.setForeground(QtGui.QBrush(QtGui.QColor("#b42318")))
        cell.setToolTip(f"{path}\n{reason}")
        self.curve_table.setItem(row, DETECTOR_COLUMNS.get(detector, 1), cell)

    def _row_curve_index(self, row: int, detector: str) -> int | None:
        item = self.curve_table.item(row, DETECTOR_COLUMNS[detector])
        value = None if item is None else item.data(INDEX_ROLE)
        return None if value is None else int(value)

    @Slot(object)
    def add_curve(self, payload: object) -> None:
        record = self.store.add_payload(dict(payload))
        row = self._set_curve_cell(record, len(self.store.records) - 1)
        self._failed.pop((pair_key(record.source_path), record.detector), None)
        if not self.following:
            return  # paused: the user's plot, selection and scroll position stay
        self.curve_table.scrollToItem(self.curve_table.item(row, 0))
        # Live view: plot a SAXS/WAXS pair only once both files of the same
        # exposure are reduced; until then the previous pair stays on screen.
        # With a single detector each curve is plotted as soon as it arrives.
        if any(self._row_curve_index(row, detector) is None for detector in self._detectors):
            self.selection_status.setText(
                f"{len(self.store.records)} reduced curve(s). Waiting for the other detector's "
                f"{PureWindowsPath(record.source_path).name}."
            )
            return
        self._pending_row = row
        self._schedule_display()

    @Slot(str, str, str)
    def mark_failed(self, detector: str, path: str, reason: str) -> None:
        """Show a raw file the engine could not reduce as 'failed' in its detector column."""
        if detector not in self._detectors or not path:
            return
        self._failed[(pair_key(path), detector)] = (path, reason)
        self._set_failed_cell(detector, path, reason)

    @Slot(str, object, object)
    def update_detector_image(self, detector: str, image: object, metadata: object) -> None:
        info = dict(metadata)
        self._pending_images[detector] = (np.asarray(image), curve_file_label(str(info.get("source_path", "")), detector))
        self._schedule_display()

    def _schedule_display(self) -> None:
        if not self._display_timer.isActive():
            self._display_timer.start()

    def flush_display(self) -> None:
        """Draw the newest pending pair and, if their tab is showing, the newest detector images."""
        self._display_timer.stop()
        if self._pending_row is not None and self.following:
            row, self._pending_row = self._pending_row, None
            self._live_selecting = True
            try:
                self.curve_table.clearSelection()
                self.curve_table.selectRow(row)
            finally:
                self._live_selecting = False
            self.plot_selected(switch_tab=False)
        if self._pending_images and self.tabs.currentIndex() == 1:
            pending, self._pending_images = self._pending_images, {}
            for detector, (image, title) in pending.items():
                self._draw_detector_image(detector, image, title)

    def _draw_detector_image(self, detector: str, image: np.ndarray, title: str) -> None:
        display = np.log1p(np.clip(np.asarray(image, dtype=float), 0.0, None))
        for figure, canvas, axis in self.image_views.get(detector, []):
            artist = self._image_artists.get(detector)
            if artist is not None and artist.get_array().shape == display.shape:
                artist.set_data(display)  # in place: no axes rebuild or layout pass
                artist.set_clim(float(np.min(display)), float(np.max(display)))
            else:
                axis.clear()
                self._image_artists[detector] = axis.imshow(
                    display, origin="lower", cmap="magma", interpolation="nearest", aspect="equal"
                )
                axis.set_xlabel("Detector x (pixel)")
                axis.set_ylabel("Detector y (pixel)")
                figure.tight_layout()
            axis.set_title(title)
            canvas.draw_idle()

    def selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self.curve_table.selectionModel().selectedIndexes()})

    def selected_indices(self, detectors: tuple[str, ...] | None = None) -> list[int]:
        """Store indices of the reduced curves of *detectors* (default: this mode's) in the selected rows."""
        detectors = self._detectors if detectors is None else detectors
        indices = [self._row_curve_index(row, detector) for row in self.selected_rows() for detector in detectors]
        return sorted(index for index in indices if index is not None)

    def plot_selected(self, *, switch_tab: bool = True, user: bool = False) -> None:
        indices = self.selected_indices()
        if not indices:
            self.selection_status.setText("Select one or more completed curves.")
            return
        if user:
            self.set_following(False)  # keep this plot while the scan goes on
        self.curve_axis.clear()
        # SAXS first, then WAXS, so a detector keeps the same colour from one
        # live update to the next regardless of which frame arrived last.
        ordered = sorted(indices[:100], key=lambda i: (DETECTOR_ORDER.get(self.store.records[i].detector, 99), i))
        for number, index in enumerate(ordered):
            record = self.store.records[index]
            self.curve_axis.plot(
                record.q,
                record.intensity,
                linewidth=1.0,
                color=PUBLICATION_COLORS[number % len(PUBLICATION_COLORS)],
                label=record.label,
            )
        self._style_iq_axis()
        if len(indices) <= 15:
            self.curve_axis.legend(fontsize=7, loc="best")
        self.curve_figure.tight_layout()
        self.curve_canvas.draw_idle()
        if switch_tab:
            self.tabs.setCurrentIndex(0)
        suffix = " (first 100 shown)" if len(indices) > 100 else ""
        paused = "" if self.following else " Live view paused; Follow Latest resumes it."
        self.selection_status.setText(f"Plotted {min(len(indices), 100)} selected curve(s){suffix}.{paused}")

    def run_qc(self, detector: str) -> None:
        try:
            label, series = self.store.frame_series(self.selected_indices((detector,)))
            self.qc_widget.set_frame_series(label, series, analyze=True)
        except ValueError as exc:
            self.selection_status.setText(str(exc))
            return
        self.tabs.setCurrentIndex(2)
        self.selection_status.setText(f"QC calculated from {series.frame_index.size} selected in-memory curves.")

    def _style_iq_axis(self) -> None:
        self.curve_axis.set_xscale("log")
        self.curve_axis.set_yscale("log")
        self.curve_axis.set_xlabel(IQ_X_LABEL)
        self.curve_axis.set_ylabel(IQ_Y_LABEL)
        self.curve_axis.grid(True, which="both", color="#d9dde3", linewidth=0.5, alpha=0.75)
