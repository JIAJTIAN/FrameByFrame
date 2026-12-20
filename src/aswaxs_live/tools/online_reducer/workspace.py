from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Callable

import numpy as np
from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets, Signal, Slot
from aswaxs_live.app.cursor_readout import CursorReadout, attach_matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from dataclasses import replace

from aswaxs_live.tools.iq_viewer.qc_widget import FrameStabilityWidget
from aswaxs_live.tools.iq_viewer.viewer import IQ_X_LABEL, IQ_Y_LABEL, H5CurveRecord, H5MetadataPanel
from aswaxs_live.tools.viewer.curves import (
    LEVEL_MONITOR,
    AverageError,
    BackgroundSlots,
    ViewCurve,
    average,
    header_note,
    kind_for_detector,
    level_note,
    subtract,
)
from aswaxs_live.tools.viewer.export import (
    ExportRefused,
    curve_energy,
    default_export_name,
    export_aswaxs_series,
    missing_energy_message,
    same_energy_groups,
    same_energy_text,
    series_paths,
)
from aswaxs_live.tools.viewer.files_panel import FilesPanel
from aswaxs_live.tools.viewer.plotting import PlotOptions, draw_curves, prepared_curves
from aswaxs_live.tools.viewer.processed_panel import ProcessedPanel
from aswaxs_live.tools.viewer.raw_frames import (
    RawFrameReducer,
    default_cache_dir,
    raw_image_shape,
    read_raw_image,
)
from aswaxs_live.reduction.frame_qc import FrameSeries
from aswaxs_live.tools.viewer.curves import interpolate_to_q

from .session import (
    HistoryIndex,
    OnlineCurveRecord,
    OnlineCurveStore,
    PlanFile,
    curve_file_label,
    file_key,
    find_plan_files,
    pair_key,
    plan_key,
    plan_label,
    read_plan_file,
)

DETECTOR_ORDER = {"Pil300K": 0, "Eig1M": 1}
DETECTOR_COLUMNS = {"Pil300K": 1, "Eig1M": 2}
DETECTOR_LABELS = {"Pil300K": "SAXS", "Eig1M": "WAXS"}
INDEX_ROLE = QtCore.Qt.ItemDataRole.UserRole
PLAN_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1
SORT_ROLE = QtCore.Qt.ItemDataRole.UserRole + 2
# Live redraws are coalesced: at most one redraw per interval, showing only the
# newest SAXS/WAXS pair and detector images. Drawing every frame would take
# longer than reducing it and the window would fall behind.
DISPLAY_INTERVAL_MS = 250
# Plotting more curves than this shows an evenly spaced subset of the selection.
PLOT_LIMIT = 100
# During a plan the saved curves in RAM are trimmed to the newest
# LOADED_CURVE_LIMIT per detector once every this many reduced curves.
TRIM_EVERY = 200
WAITING_COLOR = "#8a94a3"
FAILED_COLOR = "#b42318"
# Detector image Mask option: the integration mask (sent with each image) shown or not.
MASK_OFF = "Off"
MASK_HIDE = "Hide"
MASK_SHADE = "Shade"
MASK_MODES = (MASK_OFF, MASK_HIDE, MASK_SHADE)
MASK_SHADE_RGBA = (0.10, 0.75, 1.0, 0.45)  # cyan: stands out on the magma colour map


# Raw-frame curves kept in RAM (they are also cached on disk); oldest dropped first.
RAW_CURVE_LIMIT = 2000


class _RawSignals(QtCore.QObject):
    done = Signal(object, object)  # {path: (ViewCurve, source)}, {path: error}


class _RawJob(QtCore.QRunnable):
    """Integrate (or read back) raw frames off the GUI thread."""

    def __init__(self, reducer: RawFrameReducer, files: list[tuple[str, str]]) -> None:
        super().__init__()
        self.reducer = reducer
        self.files = list(files)
        self.signals = _RawSignals()

    def run(self) -> None:
        curves: dict[str, tuple[ViewCurve, str]] = {}
        errors: dict[str, str] = {}
        for detector, path in self.files:
            try:
                curves[path] = (self.reducer.reduce(path, detector), self.reducer.last_source)
            except Exception as exc:  # noqa: BLE001 - shown on the frame's row
                errors[path] = str(exc)
        self.signals.done.emit(curves, errors)


class _LoaderSignals(QtCore.QObject):
    loaded = Signal(object, object)  # [PlanFile], [paths that could not be read]


class _PlanFileLoader(QtCore.QRunnable):
    """Read saved plans' metadata (not their curves) off the GUI thread."""

    def __init__(self, paths: list[str] | None = None, folder: str | None = None, skip: set[str] | None = None) -> None:
        super().__init__()
        self.paths = list(paths or [])
        self.folder = folder
        # Keys of files the live reducer is appending to: opening one here could make its next append fail.
        self.skip = set(skip or ())
        self.signals = _LoaderSignals()

    def run(self) -> None:
        paths = list(self.paths)
        if self.folder:
            try:
                paths.extend(find_plan_files(self.folder))
            except OSError:
                pass
        plans: list[PlanFile] = []
        missing: list[str] = []
        for path in paths:
            if file_key(path) in self.skip:
                continue
            plan = read_plan_file(path)
            (plans.append(plan) if plan is not None else missing.append(path))
        self.signals.loaded.emit(plans, missing)


def _section(title: str) -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
    """A titled part of the left column; the title row is the layout's first item."""
    widget = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(widget)
    layout.setContentsMargins(0, 2, 0, 0)
    layout.setSpacing(3)
    row = QtWidgets.QHBoxLayout()
    label = QtWidgets.QLabel(title)
    label.setStyleSheet("font-weight: bold;")
    row.addWidget(label, 1)
    layout.addLayout(row)
    return widget, layout


class OnlineAnalysisWorkspace(QtWidgets.QWidget):
    """Curve browser (every plan, live and saved), detector images, and frame QC.

    The browser lists one node per Bluesky plan with one row per exposure under
    it. A new plan adds a node; earlier plans stay listed. Curves of the live
    plan are kept in RAM; curves of earlier plans are read back from their
    ``*_frames_1d.h5`` rows when they are plotted. With *history_path* the list
    of saved plan files survives a restart.
    """

    history_loaded = Signal(int)  # plans added

    def __init__(self, parent: QtWidgets.QWidget | None = None, history_path: str | Path | None = None) -> None:
        super().__init__(parent)
        self.store = OnlineCurveStore()
        self.history = HistoryIndex(history_path)
        # Detectors of the current mode; SAXS + WAXS until set_detectors() says otherwise.
        self._detectors: tuple[str, ...] = tuple(DETECTOR_COLUMNS)
        self._pending_key: tuple[str, str] | None = None
        self._plan_items: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._plan_meta: dict[str, tuple[str, str]] = {}  # key -> (label, sort key)
        self._plan_files: dict[str, set[str]] = {}  # key -> frames_1d files
        self._plan_counts: dict[str, dict[str, int]] = {}  # key -> reduced curves per detector
        self._file_items: dict[tuple[str, str], QtWidgets.QTreeWidgetItem] = {}
        self._failed: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._live_plan: dict[str, str] = {}  # detector -> plan key of its newest curve
        self._live_scan: dict[str, str] = {}  # detector -> scan id of its newest plan start
        self._run_id = ""
        self._latest_plan: str | None = None
        self._plotted: set[int] = set()  # store indices drawn in the I(q) plot
        self._added_since_trim = 0
        self._live_files: set[str] = set()  # frames_1d files written by this session's reducer
        self._listed_files: set[str] = set()  # frames_1d files whose rows are in the store
        self._loaders: list[_PlanFileLoader] = []
        self._pending_images: dict[str, tuple[np.ndarray, str, np.ndarray | None]] = {}
        self._image_artists: dict[str, object] = {}
        self._mask_artists: dict[str, object] = {}
        # Redrawn when the range or the mask option changes.
        self._last_images: dict[str, tuple[np.ndarray, str, np.ndarray | None]] = {}
        self._display_timer = QtCore.QTimer(self)
        self._display_timer.setSingleShot(True)
        self._display_timer.setInterval(DISPLAY_INTERVAL_MS)
        self._display_timer.timeout.connect(self.flush_display)
        # True while the live view changes the selection itself, so that only a
        # selection made by the user pauses Follow Latest.
        self._live_selecting = False
        # Live rows the live view selected itself; a user plot of only these keeps following.
        self._follow_selection: set[int] = set()
        # One background per curve kind (SAXS, WAXS, Combined), used by every plot until cleared.
        self.backgrounds = BackgroundSlots()
        # Raw detector frames: integrated with the online PONI/mask, cached on this PC.
        self.raw_reducer = RawFrameReducer(default_cache_dir())
        self._raw_curves: dict[str, ViewCurve] = {}
        self._raw_job: _RawJob | None = None
        self._raw_queue: list[tuple[str, str]] = []
        self._raw_declined: set[str] = set()  # detectors whose calibration the user did not give
        self._raw_failed: dict[str, str] = {}  # raw path -> error; not retried until the calibration changes
        self._raw_running: set[str] = set()  # raw paths in the job now running
        self._raw_asking = False  # a calibration dialog is open (its event loop can re-enter _start_raw)
        # The QC tab reloads the stored QC of the Files selection only after that selection changed.
        self._qc_file_dirty = True
        self._build_ui()
        self.curve_tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.files_panel.status.connect(self.selection_status.setText)
        self.files_panel.activated.connect(lambda: self.plot_selected(user=True))
        self.files_panel.plan_files_opened.connect(lambda paths: self.load_history(list(paths)))
        self.files_panel.processed_opened.connect(lambda curves: self.processed_panel.add(list(curves), from_file=True))
        self.files_panel.metadata_requested.connect(self.show_metadata)
        self.processed_panel.status.connect(self.selection_status.setText)
        self.files_panel.selection_changed.connect(self._raw_selection_changed)
        self.files_panel.selection_changed.connect(lambda: setattr(self, "_qc_file_dirty", True))
        self.processed_panel.activated.connect(lambda: self.plot_selected(user=True))
        self.tabs.currentChanged.connect(lambda _index: self.flush_display())
        self.tabs.currentChanged.connect(self._qc_tab_shown)

    # ---- layout -------------------------------------------------------------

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
        self.list_panel.setMinimumWidth(240)
        self.list_panel.setMaximumWidth(480)
        list_layout = QtWidgets.QVBoxLayout(self.list_panel)
        list_layout.setContentsMargins(0, 0, 6, 0)
        self.list_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.list_splitter.setChildrenCollapsible(False)

        live_section, live_layout = _section("Live")
        title_row = live_layout.itemAt(0).layout()
        self.history_button = QtWidgets.QToolButton()
        self.history_button.setText("History")
        self.history_button.setToolTip("Add saved plans, collapse or remove plans from the list.")
        self.history_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.history_menu = QtWidgets.QMenu(self.history_button)
        self.add_folder_action = self.history_menu.addAction("Add Saved Plans from Folder…", self.choose_history_folder)
        self.add_folder_action.setToolTip("Search a folder and its subfolders for *_frames_1d.h5 plan files.")
        self.add_files_action = self.history_menu.addAction("Add Plan Files…", self.choose_history_files)
        self.history_menu.addSeparator()
        self.collapse_action = self.history_menu.addAction("Collapse Older Plans", self.collapse_older_plans)
        self.remove_action = self.history_menu.addAction("Remove Selected Plans from List", self.remove_selected_plans)
        self.clear_history_action = self.history_menu.addAction("Clear History List…", self.clear_history)
        self.history_button.setMenu(self.history_menu)
        title_row.addWidget(self.history_button)
        self.curve_tree = QtWidgets.QTreeWidget()
        self.curve_tree.setColumnCount(3)
        self.curve_tree.setHeaderLabels(["File", "SAXS", "WAXS"])
        self.curve_tree.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.curve_tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.curve_tree.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.curve_tree.setTextElideMode(QtCore.Qt.TextElideMode.ElideLeft)  # keep the changing end of the name
        self.curve_tree.setUniformRowHeights(True)
        self.curve_tree.setIndentation(12)
        self.curve_tree.setExpandsOnDoubleClick(False)  # double-click plots; the arrow expands
        self.curve_tree.setToolTip(
            "One node per plan. Select files, or a whole plan, then Plot or QC.\n"
            "Earlier plans stay listed; their curves are read back from the saved *_frames_1d.h5 file."
        )
        header = self.curve_tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.curve_tree.doubleClicked.connect(lambda _index: self._plot_live_double_click())
        self.curve_tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.curve_tree.customContextMenuRequested.connect(self._show_tree_menu)
        live_layout.addWidget(self.curve_tree, 1)
        self.list_splitter.addWidget(live_section)

        files_section, files_layout = _section("Files")
        self.files_panel = FilesPanel()
        self.files_panel.raw_detector = self._raw_detector
        # Where the raw-frame PONI question opens, and who hears about the folder picked
        # (the online window sets both to its Setup's PONI / mask folder rules).
        self.calibration_start: Callable[[], str] = lambda: ""
        self.calibration_picked: Callable[[str], None] = lambda _folder: None
        files_layout.addWidget(self.files_panel, 1)
        self.list_splitter.addWidget(files_section)

        processed_section, processed_layout = _section("Processed")
        self.processed_panel = ProcessedPanel()
        processed_layout.addWidget(self.processed_panel, 1)
        self.list_splitter.addWidget(processed_section)
        self.list_splitter.setSizes([340, 220, 140])
        list_layout.addWidget(self.list_splitter, 1)

        buttons = QtWidgets.QGridLayout()
        buttons.setSpacing(5)
        self.plot_button = QtWidgets.QPushButton("Plot Selected")
        self.plot_button.setObjectName("PrimaryActionButton")
        self.plot_button.setToolTip("Plot the selected curves of all three lists (background subtracted when one is set).")
        self.plot_button.clicked.connect(lambda _checked=False: self.plot_selected(user=True))
        buttons.addWidget(self.plot_button, 0, 0, 1, 2)
        self.background_button = QtWidgets.QPushButton("Background")
        self.background_button.setToolTip(
            "Use the selected curve(s) as the background: one per detector (SAXS, WAXS) or a combined curve.\n"
            "Every later plot, also the live view, is shown minus factor × background until you clear it."
        )
        self.background_button.clicked.connect(self.set_background_from_selection)
        self.clear_background_button = QtWidgets.QPushButton("Clear Background")
        self.clear_background_button.clicked.connect(self.clear_background)
        self.average_button = QtWidgets.QPushButton("Average")
        self.average_button.setToolTip(
            "Average the selected curves (per detector) into the Processed list.\n"
            "Curves of different energies, or whose q ranges do not overlap, are not averaged."
        )
        self.average_button.clicked.connect(self.average_selection)
        self.subtract_button = QtWidgets.QPushButton("Subtract && Keep")
        self.subtract_button.setToolTip("Put the selected curves minus the background into the Processed list.")
        self.subtract_button.clicked.connect(self.subtract_and_keep)
        self.export_button = QtWidgets.QPushButton("Export ASWAXS format…")
        self.export_button.setToolTip(
            "Write the selected curves as an ASWAXS-format series for XAnoS: energy_001_<name>_final.dat, ...\n"
            "in ascending energy, plus aswaxs_file_list.txt. You choose the folder, then the name.\n"
            "The files hold I as plotted without the absolute scale (a background subtraction stays applied);\n"
            "each curve's CF and thickness are in its header, where XAnoS applies them."
        )
        self.export_button.clicked.connect(lambda _checked=False: self.export_selection())
        # Two columns so every caption fits the narrow list column: background, new curves, output, QC.
        buttons.addWidget(self.background_button, 1, 0)
        buttons.addWidget(self.clear_background_button, 1, 1)
        buttons.addWidget(self.average_button, 2, 0)
        buttons.addWidget(self.subtract_button, 2, 1)
        buttons.addWidget(self.export_button, 3, 0, 1, 2)
        self.qc_buttons: dict[str, QtWidgets.QPushButton] = {}
        for column, detector in enumerate(("Pil300K", "Eig1M")):
            button = QtWidgets.QPushButton(f"QC {DETECTOR_LABELS[detector]}")
            button.setToolTip(f"Frame-stability QC on the {DETECTOR_LABELS[detector]} ({detector}) curves of the selected rows or plans.")
            button.clicked.connect(lambda _checked=False, name=detector: self.run_qc(name))
            self.qc_buttons[detector] = button
            buttons.addWidget(button, 4, column)
        buttons.setColumnStretch(0, 1)
        buttons.setColumnStretch(1, 1)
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
        self.metadata_panel = H5MetadataPanel(self)
        self.tabs.addTab(self.metadata_panel, "HDF5 Metadata")
        self.splitter.addWidget(self.tabs)
        self.splitter.setSizes([290, 1000])
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)

    def _show_tree_menu(self, position: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self.curve_tree)
        has_selection = bool(self.curve_tree.selectedItems())
        plot = menu.addAction("Plot Selected", lambda: self.plot_selected(user=True))
        plot.setEnabled(has_selection)
        for detector in self._detectors:
            action = menu.addAction(f"QC {DETECTOR_LABELS[detector]}", lambda name=detector: self.run_qc(name))
            action.setEnabled(has_selection)
        menu.addSeparator()
        menu.addAction("Expand All Plans", self.curve_tree.expandAll)
        menu.addAction("Collapse Older Plans", self.collapse_older_plans)
        menu.addSeparator()
        remove = menu.addAction("Remove Selected Plans from List", self.remove_selected_plans)
        remove.setEnabled(bool(self._selected_plan_keys()))
        menu.exec(self.curve_tree.viewport().mapToGlobal(position))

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
        key = self._newest_complete_key()
        if key is not None:
            self._pending_key = key
            self.flush_display()
        else:
            self.selection_status.setText("Following the newest curves.")

    def _on_selection_changed(self) -> None:
        if self._live_selecting:
            return
        self._follow_selection = set()  # the user's own Live selection from now on
        if self.following and self.curve_tree.selectedItems():
            self.set_following(False)

    def _newest_complete_key(self) -> tuple[str, str] | None:
        """Newest exposure of the newest plan with at least one reduced curve."""
        plan = self._plan_items.get(self._latest_plan or "")
        if plan is None:
            return None
        for number in range(plan.childCount() - 1, -1, -1):
            item = plan.child(number)
            if any(self._item_curve_index(item, detector) is not None for detector in self._detectors):
                return self._item_key(item)
        return None

    def _set_browser_visible(self, visible: bool) -> None:
        self.list_panel.setVisible(visible)
        self.browser_button.setArrowType(QtCore.Qt.ArrowType.DownArrow if visible else QtCore.Qt.ArrowType.RightArrow)
        if visible:
            self.splitter.setSizes([290, max(700, self.splitter.width() - 290)])

    def _curve_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.curve_figure = Figure(figsize=(7, 6), dpi=100, facecolor="white")
        self.curve_canvas = FigureCanvas(self.curve_figure)
        self.curve_toolbar = NavigationToolbar(self.curve_canvas, self, coordinates=False)
        self.curve_axis = self.curve_figure.add_subplot(111)
        self._style_iq_axis()
        options = QtWidgets.QHBoxLayout()
        self.log_q_check = QtWidgets.QCheckBox("log q")
        self.log_i_check = QtWidgets.QCheckBox("log I")
        self.error_check = QtWidgets.QCheckBox("errors")
        self.legend_check = QtWidgets.QCheckBox("legend")
        self.absolute_check = QtWidgets.QCheckBox("Absolute scale: I × CF / thickness")
        self.absolute_check.setToolTip(
            "analysis.h5 curves that have a calibration factor are shown as I × CF / thickness (cm⁻¹),\n"
            "applied after the background subtraction. Other curves are marked (no CF)."
        )
        for box, checked in ((self.log_q_check, True), (self.log_i_check, True), (self.error_check, False),
                             (self.legend_check, True), (self.absolute_check, False)):
            box.setChecked(checked)
            box.toggled.connect(lambda _checked: self._replot())
            options.addWidget(box)
        options.addStretch(1)
        layout.addLayout(options)
        layout.addWidget(self.curve_toolbar)
        layout.addWidget(self.curve_canvas, 1)
        self.curve_cursor = CursorReadout()
        attach_matplotlib(self.curve_canvas, self.curve_cursor)
        layout.addWidget(self.curve_cursor)
        bar = QtWidgets.QHBoxLayout()
        self.background_label = QtWidgets.QLabel(self.backgrounds.label())
        self.background_label.setWordWrap(True)
        self.background_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.background_factor_spin = QtWidgets.QDoubleSpinBox()
        self.background_factor_spin.setDecimals(4)
        self.background_factor_spin.setRange(-10.0, 10.0)
        self.background_factor_spin.setSingleStep(0.01)
        self.background_factor_spin.setValue(self.backgrounds.factor)
        self.background_factor_spin.setToolTip("Plotted curve = curve − factor × background.")
        self.background_factor_spin.valueChanged.connect(self._factor_changed)
        bar_clear = QtWidgets.QToolButton()
        bar_clear.setText("Clear")
        bar_clear.clicked.connect(self.clear_background)
        bar.addWidget(self.background_label, 1)
        bar.addWidget(QtWidgets.QLabel("Factor"))
        bar.addWidget(self.background_factor_spin)
        bar.addWidget(bar_clear)
        layout.addLayout(bar)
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
        layout.addWidget(self._image_range_bar())
        layout.addWidget(NavigationToolbar(self.image_canvas, self, coordinates=False))
        layout.addWidget(self.image_canvas, 1)
        self.image_cursor = CursorReadout()
        attach_matplotlib(self.image_canvas, self.image_cursor)
        layout.addWidget(self.image_cursor)
        return page

    def _image_range_bar(self) -> QtWidgets.QWidget:
        """Per detector: Auto or a fixed Min/Max in counts (log colour scale), and the Mask option."""
        bar = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        self.image_range_boxes: dict[str, QtWidgets.QGroupBox] = {}
        self.image_range_auto: dict[str, QtWidgets.QCheckBox] = {}
        self.image_range_min: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self.image_range_max: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self.image_mask_boxes: dict[str, QtWidgets.QComboBox] = {}
        for detector in DETECTOR_COLUMNS:
            box = QtWidgets.QGroupBox(f"{DETECTOR_LABELS[detector]} image ({detector})")
            row = QtWidgets.QHBoxLayout(box)
            row.setContentsMargins(6, 2, 6, 2)
            auto = QtWidgets.QCheckBox("Auto")
            auto.setChecked(True)
            auto.setToolTip("Scale each new image from its lowest to its highest pixel.")
            spins = []
            for label, value in (("Min", 0.0), ("Max", 1000.0)):
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(0.0, 1e12)
                spin.setDecimals(0)
                spin.setValue(value)
                spin.setKeyboardTracking(False)  # apply on Enter / focus out, not on every digit
                spin.setSuffix(" counts")
                spin.setMinimumWidth(110)
                spin.setToolTip(f"{label} of the colour scale in detector counts; untick Auto to use it.")
                row.addWidget(QtWidgets.QLabel(label))
                row.addWidget(spin)
                spins.append(spin)
            row.insertWidget(0, auto)
            mask_combo = QtWidgets.QComboBox()
            mask_combo.addItems(MASK_MODES)
            mask_combo.setToolTip(
                "The reducer's mask on this image.\n"
                "Off: image as recorded. Hide: masked pixels blank. Shade: masked pixels tinted.\n"
                "Hide and Shade take the Auto range from the unmasked pixels."
            )
            mask_combo.setEnabled(False)  # until an image arrives with a mask
            mask_combo.currentTextChanged.connect(lambda _text, d=detector: self._redraw_last_image(d))
            row.addSpacing(12)
            row.addWidget(QtWidgets.QLabel("Mask"))
            row.addWidget(mask_combo)
            self.image_mask_boxes[detector] = mask_combo
            row.addStretch(1)
            low, high = spins
            low.setEnabled(False)
            high.setEnabled(False)
            auto.toggled.connect(lambda _checked, d=detector: self._image_range_changed(d))
            low.valueChanged.connect(lambda _value, d=detector: self._image_range_changed(d))
            high.valueChanged.connect(lambda _value, d=detector: self._image_range_changed(d))
            box.setVisible(detector in self._detectors)
            self.image_range_boxes[detector] = box
            self.image_range_auto[detector] = auto
            self.image_range_min[detector] = low
            self.image_range_max[detector] = high
            layout.addWidget(box)
        return bar

    def image_range(self, detector: str) -> tuple[float, float] | None:
        """(min, max) counts of *detector*'s colour scale; None = auto."""
        if self.image_range_auto[detector].isChecked():
            return None
        low, high = self.image_range_min[detector].value(), self.image_range_max[detector].value()
        return (low, high) if high > low else None

    def set_image_range(self, detector: str, value: tuple[float, float] | None) -> None:
        """None = auto; otherwise a fixed (min, max) in counts."""
        if value is not None:
            for spin, number in ((self.image_range_min[detector], value[0]), (self.image_range_max[detector], value[1])):
                spin.blockSignals(True)
                spin.setValue(float(number))
                spin.blockSignals(False)
        self.image_range_auto[detector].setChecked(value is None)
        self._image_range_changed(detector)

    def image_range_state(self) -> dict[str, list[float] | None]:
        return {detector: (list(value) if (value := self.image_range(detector)) else None) for detector in DETECTOR_COLUMNS}

    def restore_image_range_state(self, state: object) -> None:
        if not isinstance(state, dict):
            return
        for detector in DETECTOR_COLUMNS:
            value = state.get(detector)
            try:
                pair = None if value is None else (float(value[0]), float(value[1]))
            except (TypeError, ValueError, IndexError):
                continue
            self.set_image_range(detector, pair if pair is None or pair[1] > pair[0] else None)

    def _image_range_changed(self, detector: str) -> None:
        auto = self.image_range_auto[detector].isChecked()
        self.image_range_min[detector].setEnabled(not auto)
        self.image_range_max[detector].setEnabled(not auto)
        invalid = not auto and self.image_range_max[detector].value() <= self.image_range_min[detector].value()
        # Max <= Min: keep the image as it is and mark the boxes until the range is valid again.
        style = "QDoubleSpinBox { background: #ffd6d6; }" if invalid else ""
        self.image_range_min[detector].setStyleSheet(style)
        self.image_range_max[detector].setStyleSheet(style)
        if invalid:
            return
        self._redraw_last_image(detector)

    def _redraw_last_image(self, detector: str) -> None:
        last = self._last_images.get(detector)
        if last is not None:
            self._draw_detector_image(detector, *last)

    def image_mask_mode(self, detector: str) -> str:
        return self.image_mask_boxes[detector].currentText()

    def set_image_mask_mode(self, detector: str, mode: str) -> None:
        if mode in MASK_MODES:
            self.image_mask_boxes[detector].setCurrentText(mode)  # redraws through the signal

    def image_mask_state(self) -> dict[str, str]:
        return {detector: self.image_mask_mode(detector) for detector in DETECTOR_COLUMNS}

    def restore_image_mask_state(self, state: object) -> None:
        if not isinstance(state, dict):
            return
        for detector in DETECTOR_COLUMNS:
            mode = state.get(detector)
            if isinstance(mode, str) and mode in MASK_MODES:
                self.set_image_mask_mode(detector, mode)

    def _build_image_axes(self) -> None:
        """One image panel per detector of the current mode."""
        self.image_figure.clear()
        self._image_artists.clear()
        self._mask_artists.clear()
        self.image_views = {detector: [] for detector in DETECTOR_COLUMNS}
        axes = np.atleast_1d(self.image_figure.subplots(1, len(self._detectors)))
        for detector, axis in zip(self._detectors, axes):
            axis.set_title(f"{detector} / {DETECTOR_LABELS[detector]}")
            axis.set_axis_off()
            self.image_views[detector].append((self.image_figure, self.image_canvas, axis))
        self.image_canvas.draw_idle()

    # ---- detectors and plans ------------------------------------------------

    @property
    def detectors(self) -> tuple[str, ...]:
        return self._detectors

    def set_detectors(self, detectors: tuple[str, ...]) -> None:
        """Show only *detectors* (SAXS + WAXS, or a single detector); the listed plans stay."""
        detectors = tuple(detector for detector in DETECTOR_COLUMNS if detector in detectors)
        if not detectors:
            raise ValueError("At least one of Pil300K / Eig1M is needed.")
        if detectors == self._detectors:
            return
        self._detectors = detectors
        self._pending_key = None
        self._pending_images.clear()
        for detector, column in DETECTOR_COLUMNS.items():
            self.curve_tree.setColumnHidden(column, detector not in detectors)
            self.qc_buttons[detector].setVisible(detector in detectors)
            self.image_range_boxes[detector].setVisible(detector in detectors)
        names = " and ".join(DETECTOR_LABELS[detector] for detector in detectors)
        self.plot_button.setToolTip(f"Plot the {names} curves of the selected rows or plans.")
        self._build_image_axes()

    @Slot(str)
    @Slot(str, str)
    def clear_detector(self, detector: str, scan_id: str = "") -> None:
        """A new plan started for *detector*: its curves go under a new plan node.

        Earlier plans stay listed (collapsed); their saved curves are dropped
        from RAM and read back from their frames_1d file when plotted.
        """
        self._live_scan[detector] = str(scan_id or "")
        self._live_plan.pop(detector, None)
        self._pending_key = None
        self.store.release_detector(detector)
        self.set_following(True)  # the curves plotted by hand belonged to the old plan
        scan = f" S{scan_id}" if scan_id else ""
        self.selection_status.setText(
            f"New plan{scan} started ({detector}) — waiting for reduced curves. Earlier plans stay in the list."
        )

    def _plan_item(self, key: str, label: str, sort_key: str, *, expand: bool) -> QtWidgets.QTreeWidgetItem:
        item = self._plan_items.get(key)
        if item is not None:
            return item
        self._plan_meta[key] = (label, sort_key)
        item = QtWidgets.QTreeWidgetItem([label, "", ""])
        item.setData(0, PLAN_ROLE, key)
        item.setData(0, SORT_ROLE, sort_key)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        position = self.curve_tree.topLevelItemCount()
        for number in range(self.curve_tree.topLevelItemCount()):
            if str(self.curve_tree.topLevelItem(number).data(0, SORT_ROLE)) > sort_key:
                position = number
                break
        self.curve_tree.insertTopLevelItem(position, item)
        self._plan_items[key] = item
        self._plan_files.setdefault(key, set())
        self._plan_counts[key] = {detector: 0 for detector in DETECTOR_COLUMNS}
        item.setExpanded(expand)
        return item

    def _update_plan_item(self, key: str) -> None:
        item = self._plan_items.get(key)
        if item is None:
            return
        counts = self._plan_counts[key]
        for detector, column in DETECTOR_COLUMNS.items():
            item.setText(column, str(counts[detector]) if counts[detector] else "")
            item.setTextAlignment(column, QtCore.Qt.AlignmentFlag.AlignCenter)
        label, sort_key = self._plan_meta[key]
        files = sorted(self._plan_files.get(key, ()))
        when = sort_key.replace("T", " ")[:19] if sort_key else "unknown time"
        live = " (live)" if key in self._live_plan.values() else ""
        tip = [f"{label}{live}", f"started {when}", f"{item.childCount()} exposure(s)"]
        tip += files or ["curves not saved to a frames_1d file"]
        item.setToolTip(0, "\n".join(tip))

    def collapse_older_plans(self) -> None:
        for key, item in self._plan_items.items():
            item.setExpanded(key == self._latest_plan)

    def _row_for(self, key: str, source_path: str) -> QtWidgets.QTreeWidgetItem:
        file_key = (key, pair_key(source_path))
        item = self._file_items.get(file_key)
        if item is None:
            name = PureWindowsPath(source_path).name
            item = QtWidgets.QTreeWidgetItem([name, "", ""])
            item.setToolTip(0, name)
            for detector in self._detectors:
                column = DETECTOR_COLUMNS[detector]
                item.setText(column, "\u2014")
                item.setForeground(column, QtGui.QBrush(QtGui.QColor(WAITING_COLOR)))
                item.setToolTip(column, f"No {DETECTOR_LABELS[detector]} file with this name reduced (yet)")
                item.setTextAlignment(column, QtCore.Qt.AlignmentFlag.AlignCenter)
            self._plan_items[key].addChild(item)
            self._file_items[file_key] = item
        return item

    def _set_curve_cell(self, record: OnlineCurveRecord, index: int) -> QtWidgets.QTreeWidgetItem:
        item = self._row_for(record.plan_key, record.source_path)
        column = DETECTOR_COLUMNS.get(record.detector, 1)
        if item.data(column, INDEX_ROLE) is None and record.detector in DETECTOR_COLUMNS:
            self._plan_counts[record.plan_key][record.detector] += 1
        item.setText(column, "✓")
        item.setForeground(column, QtGui.QBrush(self.curve_tree.palette().color(QtGui.QPalette.ColorRole.Text)))
        item.setTextAlignment(column, QtCore.Qt.AlignmentFlag.AlignCenter)
        item.setData(column, INDEX_ROLE, index)
        energy = f"\n{record.energy_kev:.4f} keV" if np.isfinite(record.energy_kev) else ""
        item.setToolTip(column, f"{record.source_path}{energy}\nmonitor {record.monitor_value:g}")
        return item

    def _set_failed_cell(self, key: str, detector: str, path: str, reason: str) -> None:
        if key not in self._plan_items:
            return
        item = self._row_for(key, path)
        column = DETECTOR_COLUMNS.get(detector, 1)
        if item.data(column, INDEX_ROLE) is not None and detector in DETECTOR_COLUMNS:
            self._plan_counts[key][detector] -= 1
        item.setText(column, "failed")
        item.setData(column, INDEX_ROLE, None)
        item.setForeground(column, QtGui.QBrush(QtGui.QColor(FAILED_COLOR)))
        item.setToolTip(column, f"{path}\n{reason}")

    def _item_curve_index(self, item: QtWidgets.QTreeWidgetItem, detector: str) -> int | None:
        value = item.data(DETECTOR_COLUMNS[detector], INDEX_ROLE)
        return None if value is None else int(value)

    def _item_key(self, item: QtWidgets.QTreeWidgetItem) -> tuple[str, str]:
        return str(item.parent().data(0, PLAN_ROLE)), pair_key(item.text(0))

    def _rebuild_tree(self) -> None:
        """List the store again (after plans were removed: store indices changed)."""
        self.curve_tree.clear()
        self._plan_items.clear()
        self._file_items.clear()
        self._plan_counts.clear()
        meta, self._plan_meta = self._plan_meta, {}
        for index, record in enumerate(self.store.records):
            label, sort_key = meta.get(record.plan_key, (plan_label(record.experiment_title, record.scan_id), ""))
            self._plan_item(record.plan_key, label, sort_key, expand=record.plan_key == self._latest_plan)
            self._set_curve_cell(record, index)
        for (key, _pair, detector), (path, reason) in self._failed.items():
            self._set_failed_cell(key, detector, path, reason)
        for key in self._plan_items:
            self._update_plan_item(key)

    # ---- live curves --------------------------------------------------------

    @Slot(object)
    def add_curve(self, payload: object) -> None:
        payload = dict(payload)
        record = self.store.add_payload(payload)
        index = len(self.store.records) - 1
        self._run_id = str(payload.get("run_id", self._run_id) or self._run_id)
        new_plan = record.plan_key not in self._plan_items
        live_changed = self._live_plan.get(record.detector) != record.plan_key
        if live_changed:
            self._live_plan[record.detector] = record.plan_key
            # The detector's earlier plan is over: keep only its file row references.
            self.store.release_detector(record.detector, keep_plan=record.plan_key)
        self._latest_plan = record.plan_key
        self._plan_item(
            record.plan_key,
            plan_label(record.experiment_title, record.scan_id),
            datetime.now(timezone.utc).isoformat(),
            expand=True,
        )
        if new_plan or live_changed:
            self.collapse_older_plans()
        if record.frames_1d_path:
            self._live_files.add(file_key(record.frames_1d_path))
            self._listed_files.add(file_key(record.frames_1d_path))
            if record.frames_1d_path not in self._plan_files[record.plan_key]:
                self._plan_files[record.plan_key].add(record.frames_1d_path)
                self.history.add([record.frames_1d_path])
        self._added_since_trim += 1
        if self._added_since_trim >= TRIM_EVERY:
            self._added_since_trim = 0
            self.store.trim_loaded(keep=self._plotted)
        item = self._set_curve_cell(record, index)
        self._failed.pop((record.plan_key, pair_key(record.source_path), record.detector), None)
        self._update_plan_item(record.plan_key)
        if not self.following:
            return  # paused: the user's plot, selection and scroll position stay
        self.curve_tree.scrollToItem(item)
        # Live view (6.21.3): the newest exposure is plotted as soon as any detector's curve of it
        # is reduced; the other detector's curve joins it when the file with the same name arrives.
        # Neither detector waits for the other, so a partner file that never comes (or comes under
        # another name) no longer holds the plot back.
        self._pending_key = self._item_key(item)
        self._schedule_display()

    @Slot(str, str, str)
    def mark_failed(self, detector: str, path: str, reason: str) -> None:
        """Show a raw file the engine could not reduce as 'failed' in its detector column."""
        if detector not in self._detectors or not path:
            return
        key = self._live_plan.get(detector)
        if key is None:
            experiment = PureWindowsPath(path).parent.parent.name
            scan_id = self._live_scan.get(detector, "")
            key = plan_key(experiment, scan_id, self._run_id)
            self._plan_item(key, plan_label(experiment, scan_id), datetime.now(timezone.utc).isoformat(), expand=True)
            self._latest_plan = key
        self._failed[(key, pair_key(path), detector)] = (path, reason)
        self._set_failed_cell(key, detector, path, reason)
        self._update_plan_item(key)

    # ---- saved plans (history) ----------------------------------------------

    def load_history(self, paths: list[str] | None = None, *, folder: str | None = None, background: bool = True) -> None:
        """List saved plans: *paths*, every plan file under *folder*, or (default) the history list."""
        if paths is None and folder is None:
            paths = self.history.paths
        paths = [path for path in (paths or []) if file_key(path) not in self._listed_files]
        if not paths and folder is None:
            return
        loader = _PlanFileLoader(paths, folder, skip=self._live_files | self._listed_files)
        if not background:
            loader.signals.loaded.connect(self._add_plan_files)
            loader.run()
            return
        loader.setAutoDelete(False)
        self._loaders.append(loader)
        loader.signals.loaded.connect(self._add_plan_files)
        loader.signals.loaded.connect(lambda *_args, job=loader: self._loaders.remove(job) if job in self._loaders else None)
        self.selection_status.setText("Listing saved plans…")
        QtCore.QThreadPool.globalInstance().start(loader)

    def wait_for_history(self, timeout_ms: int = 10000) -> bool:
        """Block until background listing is done (tests and scripts)."""
        done = QtCore.QThreadPool.globalInstance().waitForDone(timeout_ms)
        QtWidgets.QApplication.processEvents()
        return done

    @Slot(object, object)
    def _add_plan_files(self, plans: list[PlanFile], missing: list[str]) -> None:
        added = 0
        self.curve_tree.setUpdatesEnabled(False)
        try:
            for plan in plans:
                # A file the live reducer is writing is listed from its curves already.
                if file_key(plan.path) in self._listed_files or file_key(plan.path) in self._live_files:
                    continue
                self._listed_files.add(file_key(plan.path))
                key = plan.key
                self._plan_item(key, plan_label(plan.experiment, plan.scan_id), plan.started_at, expand=False)
                self._plan_files[key].add(plan.path)
                for index in self.store.add_plan_file(plan):
                    self._set_curve_cell(self.store.records[index], index)
                self._update_plan_item(key)
                added += 1
        finally:
            self.curve_tree.setUpdatesEnabled(True)
        self.history.add([plan.path for plan in plans])
        message = f"Listed {added} saved plan file(s)." if added else "No new saved plans."
        if missing:
            message += f" {len(missing)} file(s) not found or not readable (still in the history list)."
        self.selection_status.setText(message)
        self.history_loaded.emit(added)

    def choose_history_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with saved online plans (subfolders searched)")
        if folder:
            self.load_history(folder=folder)

    def choose_history_files(self) -> None:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Saved online plans", "", "Online 1-D plans (*_frames_1d.h5);;HDF5 files (*.h5)"
        )
        if files:
            self.load_history(list(files))

    def _selected_plan_keys(self) -> set[str]:
        keys = set()
        for item in self.curve_tree.selectedItems():
            plan = item if item.parent() is None else item.parent()
            keys.add(str(plan.data(0, PLAN_ROLE)))
        return keys

    def remove_selected_plans(self) -> None:
        self.remove_plans(self._selected_plan_keys())

    def remove_plans(self, keys: set[str]) -> None:
        """Take plans off the list and the history list; their files stay on disk."""
        keys = {key for key in keys if key in self._plan_items}
        if not keys:
            return
        files = set().union(*(self._plan_files.get(key, set()) for key in keys))
        self.history.remove(files)
        self._listed_files -= {file_key(path) for path in files}
        self.store.remove_plans(keys)
        self._plotted.clear()  # store indices shift
        self._failed = {name: value for name, value in self._failed.items() if name[0] not in keys}
        for key in keys:
            self._plan_files.pop(key, None)
            self._plan_meta.pop(key, None)
            self._plan_counts.pop(key, None)
        self._live_plan = {detector: key for detector, key in self._live_plan.items() if key not in keys}
        if self._latest_plan in keys:
            self._latest_plan = None
        self._pending_key = None
        self._rebuild_tree()
        self.selection_status.setText(f"Removed {len(keys)} plan(s) from the list; their files are kept.")

    def clear_history(self, *, confirm: bool = True) -> None:
        """Remove every plan except the live ones from the list (files are kept)."""
        live = set(self._live_plan.values())
        keys = set(self._plan_items) - live
        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Clear history list",
                f"Remove {len(keys)} earlier plan(s) from the list?\nThe saved *_frames_1d.h5 files are not deleted.",
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.remove_plans(keys)
        self.history.clear()
        self.history.add(sorted(set().union(*(self._plan_files.get(key, set()) for key in live))) if live else [])

    # ---- display ------------------------------------------------------------

    @Slot(str, object, object)
    def update_detector_image(self, detector: str, image: object, metadata: object) -> None:
        info = dict(metadata)
        mask = info.get("mask")
        self._pending_images[detector] = (
            np.asarray(image),
            curve_file_label(str(info.get("source_path", "")), detector),
            None if mask is None else np.asarray(mask, dtype=bool),
        )
        self._schedule_display()

    def _schedule_display(self) -> None:
        if not self._display_timer.isActive():
            self._display_timer.start()

    def flush_display(self) -> None:
        """Draw the newest pending pair and, if their tab is showing, the newest detector images."""
        self._display_timer.stop()
        if self._pending_key is not None and self.following:
            key, self._pending_key = self._pending_key, None
            item = self._file_items.get(key)
            if item is not None:
                self._live_selecting = True
                try:
                    self.curve_tree.clearSelection()
                    item.setSelected(True)
                    self.curve_tree.setCurrentItem(item, 0, QtCore.QItemSelectionModel.SelectionFlag.NoUpdate)
                    self._follow_selection = {id(item)}
                finally:
                    self._live_selecting = False
                self.curve_tree.scrollToItem(item)
                self.plot_selected(switch_tab=False)
        if self._pending_images and self.tabs.currentIndex() == 1:
            pending, self._pending_images = self._pending_images, {}
            for detector, (image, title, mask) in pending.items():
                self._draw_detector_image(detector, image, title, mask)

    def _draw_detector_image(self, detector: str, image: np.ndarray, title: str, mask: np.ndarray | None = None) -> None:
        self._last_images[detector] = (image, title, mask)
        counts = np.clip(np.asarray(image, dtype=float), 0.0, None)
        display = np.log1p(counts)
        if mask is not None and mask.shape != display.shape:
            mask = None  # not this image's mask
        self.image_mask_boxes[detector].setEnabled(mask is not None)
        mode = self.image_mask_mode(detector) if mask is not None else MASK_OFF
        if mode == MASK_HIDE:
            display[mask] = np.nan
        fixed = self.image_range(detector)
        if fixed is None:
            in_range = np.isfinite(display) if mode == MASK_OFF else np.isfinite(display) & ~mask
            finite = display[in_range]
            clim = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 1.0)
            if self.image_range_auto[detector].isChecked():
                # Show the auto range in the boxes, so unticking Auto starts from it.
                for spin, value in ((self.image_range_min[detector], clim[0]), (self.image_range_max[detector], clim[1])):
                    spin.blockSignals(True)
                    spin.setValue(float(np.expm1(value)))
                    spin.blockSignals(False)
        else:
            clim = (float(np.log1p(fixed[0])), float(np.log1p(fixed[1])))
        if clim[1] <= clim[0]:
            clim = (clim[0], clim[0] + 1e-9)
        for figure, canvas, axis in self.image_views.get(detector, []):
            artist = self._image_artists.get(detector)
            if artist is not None and artist.get_array().shape == display.shape:
                artist.set_data(display)  # in place: no axes rebuild or layout pass
                artist.set_clim(*clim)
            else:
                axis.clear()
                self._mask_artists.pop(detector, None)  # cleared with the axis
                self._image_artists[detector] = axis.imshow(
                    display, origin="lower", cmap="magma", interpolation="nearest", aspect="equal",
                    vmin=clim[0], vmax=clim[1],
                )
                axis.set_xlabel("Detector x (pixel)")
                axis.set_ylabel("Detector y (pixel)")
                figure.tight_layout()
            overlay = self._mask_artists.get(detector)
            if mode == MASK_SHADE:
                # Only the masked pixels are drawn; the rest of the layer is transparent.
                layer = np.ma.masked_array(np.ones(display.shape), mask=~mask)
                if overlay is None:
                    overlay = self._mask_artists[detector] = axis.imshow(
                        layer, origin="lower", cmap=ListedColormap([MASK_SHADE_RGBA]),
                        interpolation="nearest", aspect="equal", vmin=0.0, vmax=1.0,
                    )
                else:
                    overlay.set_data(layer)
                overlay.set_visible(True)
            elif overlay is not None:
                overlay.set_visible(False)
            axis.set_title(title)
            canvas.draw_idle()

    # ---- selection ----------------------------------------------------------

    def file_rows(self) -> list[QtWidgets.QTreeWidgetItem]:
        """Every exposure row, in display order (plans oldest first)."""
        rows = []
        for number in range(self.curve_tree.topLevelItemCount()):
            plan = self.curve_tree.topLevelItem(number)
            rows.extend(plan.child(child) for child in range(plan.childCount()))
        return rows

    def _selected_items(self) -> list[QtWidgets.QTreeWidgetItem]:
        """Selected exposure rows; a selected plan stands for all of its rows."""
        selected = self.curve_tree.selectedItems()
        if not selected:
            return []
        chosen = {id(item) for item in selected}
        rows = []
        for number in range(self.curve_tree.topLevelItemCount()):
            plan = self.curve_tree.topLevelItem(number)
            whole = id(plan) in chosen
            for child in range(plan.childCount()):
                item = plan.child(child)
                if whole or id(item) in chosen:
                    rows.append(item)
        return rows

    def selected_rows(self) -> list[int]:
        """Positions in :meth:`file_rows` of the selected exposures."""
        chosen = {id(item) for item in self._selected_items()}
        return [number for number, item in enumerate(self.file_rows()) if id(item) in chosen]

    def select_rows(self, rows: list[int]) -> None:
        """Select exposures by their position in :meth:`file_rows` (what clicks do)."""
        items = self.file_rows()
        self.curve_tree.clearSelection()
        for row in rows:
            items[row].setSelected(True)

    def selected_indices(self, detectors: tuple[str, ...] | None = None) -> list[int]:
        """Store indices of the reduced curves of *detectors* (default: this mode's) in the selected rows."""
        detectors = self._detectors if detectors is None else detectors
        indices = [self._item_curve_index(item, detector) for item in self._selected_items() for detector in detectors]
        return sorted(index for index in indices if index is not None)

    def _plot_subset(self, indices: list[int]) -> list[int]:
        """At most PLOT_LIMIT curves, shared between detectors and evenly spaced within each."""
        by_detector: dict[str, list[int]] = {}
        for index in indices:
            by_detector.setdefault(self.store.records[index].detector, []).append(index)
        share = max(1, PLOT_LIMIT // max(1, len(by_detector)))
        chosen = []
        for detector in sorted(by_detector, key=lambda name: DETECTOR_ORDER.get(name, 99)):
            group = by_detector[detector]
            if len(group) > share:
                group = [group[int(round(i))] for i in np.linspace(0, len(group) - 1, share)]
            chosen.extend(group)
        return chosen

    def plot_selected(self, *, switch_tab: bool = True, user: bool = False) -> None:
        """Plot the selected curves of Live, Files and Processed, minus the background when one is set."""
        indices = self.selected_indices()
        # SAXS first, then WAXS, so a detector keeps the same colour from one
        # live update to the next regardless of which frame arrived last.
        ordered = self._plot_subset(indices)
        try:
            self.store.ensure_loaded(ordered)
        except ValueError as exc:
            self.selection_status.setText(str(exc))
            return
        raw_ready, raw_missing = self._raw_selection()
        if raw_missing and user:
            # Only the user's own Plot starts integration (and may ask for a PONI); the live redraw
            # timer and option toggles just draw what is ready.
            self._start_raw(raw_missing)  # plotted again when they are ready
        try:
            others = self.files_panel.selected_curves(PLOT_LIMIT) + raw_ready + self.processed_panel.selected_curves()
        except (OSError, KeyError, ValueError) as exc:
            self.selection_status.setText(f"Could not read the selected file curves: {exc}")
            return
        if not ordered and not others:
            if self._raw_job is not None:
                self.selection_status.setText("Integrating the selected raw frames…")
            else:
                self.selection_status.setText(
                    "Select one or more completed curves or a plan, or curves under Files or Processed."
                )
            return
        if user and ordered and {id(item) for item in self.curve_tree.selectedItems()} != self._follow_selection:
            self.set_following(False)  # the user's own Live rows: keep this plot while the scan goes on
        if set(ordered) != self._plotted:
            # Curves read back for the previous plot are not needed in RAM any more.
            self.store.trim_loaded(keep=set(ordered))
        self._plotted = set(ordered)
        report = draw_curves(self.curve_axis, self._live_view_curves(ordered) + others, self._plot_options(), self.backgrounds)
        self.curve_figure.tight_layout()
        self.curve_canvas.draw_idle()
        if switch_tab:
            self.tabs.setCurrentIndex(0)
        suffix = f" ({len(ordered)} of {len(indices)} live curves shown, evenly spaced)" if len(ordered) < len(indices) else ""
        background = " with background subtraction" if not self.backgrounds.is_empty else ""
        paused = "" if self.following else " Live view paused; Follow Latest resumes it."
        self.selection_status.setText(
            f"Plotted {report.plotted} selected curve(s){suffix}{background}.{report.status()}"
            f"{self.files_panel.read_note}{paused}"
        )

    def _plot_live_double_click(self) -> None:
        """Double-clicking a Live row is choosing it: the live view pauses, as selecting rows does."""
        self.set_following(False)
        self.plot_selected(user=True)

    def _plot_options(self) -> PlotOptions:
        return PlotOptions(
            log_q=self.log_q_check.isChecked(),
            log_i=self.log_i_check.isChecked(),
            errors=self.error_check.isChecked(),
            legend=self.legend_check.isChecked(),
            absolute=self.absolute_check.isChecked(),
        )

    def _live_view_curves(self, indices: list[int]) -> list[ViewCurve]:
        curves = []
        for index in indices:
            record = self.store.records[index]
            energy = float(record.energy_kev) if np.isfinite(record.energy_kev) else None
            curves.append(
                ViewCurve(
                    label=record.label,
                    q=np.asarray(record.q, dtype=float),
                    intensity=np.asarray(record.intensity, dtype=float),
                    sigma=None if record.sigma is None else np.asarray(record.sigma, dtype=float),
                    kind=kind_for_detector(record.detector),
                    level=LEVEL_MONITOR,
                    energy_kev=energy,
                    origin="live",
                    source_path=record.source_path,
                )
            )
        return curves

    def _action_live_indices(self) -> list[int]:
        """Live rows chosen by the user. The row Follow Latest selected by itself is left out when
        the user has selected curves elsewhere (Files, raw, Processed): picking a Files background
        during a scan must not take the newest live frame with it."""
        indices = self.selected_indices()
        automatic = bool(self._follow_selection) and {
            id(item) for item in self.curve_tree.selectedItems()} == self._follow_selection
        if automatic and (self.files_panel.selected_records() or self.files_panel.selected_raw_files()
                          or self.processed_panel.selected_indices()):
            return []
        return indices

    def selected_view_curves(self) -> list[ViewCurve]:
        """Every selected curve of the three lists (Live curves read back from disk when needed)."""
        indices = self._action_live_indices()
        self.store.ensure_loaded(indices)
        try:
            live = self._live_view_curves(indices)
        finally:
            self.store.trim_loaded(keep=self._plotted)
        raw_ready, raw_missing = self._raw_selection()
        if raw_missing:
            self._start_raw(raw_missing)
            raise ValueError(f"{len(raw_missing)} selected raw frame(s) are still being integrated; try again in a moment")
        files = self.files_panel.selected_curves()
        if self.files_panel.read_note:
            raise ValueError(self.files_panel.read_note.strip())  # an action must not silently drop curves
        return live + files + raw_ready + self.processed_panel.selected_curves()

    def _selection_or_message(self, action: str) -> list[ViewCurve] | None:
        try:
            curves = self.selected_view_curves()
        except (OSError, KeyError, ValueError) as exc:
            self.selection_status.setText(f"Could not read the selected curves: {exc}")
            return None
        if not curves:
            self.selection_status.setText(f"Select the curves to {action} in Live, Files or Processed.")
            return None
        return curves

    def _replot(self) -> None:
        if (self.curve_tree.selectedItems() or self.files_panel.selected_records()
                or self.files_panel.selected_raw_files() or self.processed_panel.selected_indices()):
            self.plot_selected(switch_tab=False)

    # ---- raw detector frames -------------------------------------------------

    def _raw_detector(self, path: Path) -> str | None:
        try:
            return self.raw_reducer.detector(Path(path))
        except (OSError, KeyError, ValueError):
            return None

    def set_raw_calibrations(self, calibrations: dict[str, tuple[str, str]], npt: int | None = None,
                             dataset_path: str | None = None) -> None:
        """PONI/mask per detector for raw frames (from the online setup)."""
        for detector, (poni, mask) in calibrations.items():
            if poni and mask:
                changed = self.raw_reducer.calibrations.get(detector) != (str(poni), str(mask))
                self.raw_reducer.set_calibration(detector, poni, mask)
                if changed:
                    self._forget_raw_curves(detector)
        # The setup was saved: a detector declined earlier, or frames that failed, get another try.
        self._raw_declined.clear()
        self._raw_failed.clear()
        if npt:
            self.raw_reducer.npt = int(npt)
        if dataset_path:
            self.raw_reducer.dataset_path = dataset_path

    def _raw_selection(self, detectors: tuple[str, ...] | None = None) -> tuple[list[ViewCurve], list[tuple[str, str]]]:
        ready: list[ViewCurve] = []
        missing: list[tuple[str, str]] = []
        for detector, path in self.files_panel.selected_raw_files(detectors):
            curve = self._raw_curves.get(path)
            if curve is not None:
                ready.append(curve)
            elif detector not in self._raw_declined and path not in self._raw_failed:
                missing.append((detector, path))
        return ready, missing

    def _forget_raw_curves(self, detector: str) -> None:
        """Curves integrated with *detector*'s previous calibration are not shown any more."""
        kind = kind_for_detector(detector)
        for path, curve in list(self._raw_curves.items()):
            if curve.kind == kind:
                del self._raw_curves[path]
                self.files_panel.mark_raw(path, "not reduced")

    def _ask_calibration(self, detector: str, problem: str) -> bool:
        poni, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"PONI for {detector} raw frames ({problem})", self.calibration_start(), "PONI files (*.poni);;All files (*)"
        )
        if not poni:
            return False
        self.calibration_picked(str(Path(poni).parent))
        mask, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Mask for {detector} raw frames", str(Path(poni).parent),
            "Mask files (*.npy *.edf *.tif *.tiff *.h5 *.hdf5);;All files (*)",
        )
        if not mask:
            return False
        self.raw_reducer.set_calibration(detector, poni, mask)
        self._forget_raw_curves(detector)
        return True

    def _start_raw(self, files: list[tuple[str, str]]) -> None:
        skip = ({path for _detector, path in self._raw_queue} | self._raw_running
                | set(self._raw_curves) | set(self._raw_failed))
        self._raw_queue.extend(item for item in dict.fromkeys(files) if item[1] not in skip)
        if self._raw_job is not None or self._raw_asking or not self._raw_queue:
            return
        files, self._raw_queue = self._raw_queue, []
        runnable: list[tuple[str, str]] = []
        for detector in dict.fromkeys(detector for detector, _path in files):
            mine = [item for item in files if item[0] == detector]
            try:
                shape = raw_image_shape(Path(mine[0][1]), self.raw_reducer.dataset_path)
            except (OSError, KeyError) as exc:
                for _detector, path in mine:
                    self._raw_failed[path] = str(exc)
                    self.files_panel.mark_raw(path, "failed", str(exc))
                continue
            problem = self.raw_reducer.calibration_problem(detector, shape)
            if problem:
                self._raw_asking = True
                try:
                    if self._ask_calibration(detector, problem):
                        problem = self.raw_reducer.calibration_problem(detector, shape)
                finally:
                    self._raw_asking = False
            if problem:
                self._raw_declined.add(detector)
                self.selection_status.setText(f"{detector} raw frames not integrated: {problem}.")
                for _detector, path in mine:
                    self.files_panel.mark_raw(path, "no calibration", problem)
                continue
            runnable.extend(mine)
        if not runnable:
            return
        for _detector, path in runnable:
            self.files_panel.mark_raw(path, "integrating…")
        self._raw_running = {path for _detector, path in runnable}
        job = self._raw_job = _RawJob(self.raw_reducer, runnable)
        job.setAutoDelete(False)
        job.signals.done.connect(self._raw_done)
        QtCore.QThreadPool.globalInstance().start(job)
        self.selection_status.setText(f"Integrating {len(runnable)} raw frame(s)…")

    def _raw_done(self, curves: dict, errors: dict) -> None:
        self._raw_job = None
        self._raw_running = set()
        self._raw_failed.update(errors)
        for path, (curve, source) in curves.items():
            self._raw_curves[path] = curve
            self.files_panel.mark_raw(path, "reduced", {"frames_1d": "from the online reducer's frames_1d file",
                                                         "cache": "from this PC's cache",
                                                         "integrated": "integrated now; cached on this PC"}.get(source, ""))
        while len(self._raw_curves) > RAW_CURVE_LIMIT:
            self._raw_curves.pop(next(iter(self._raw_curves)))
        for path, error in errors.items():
            self.files_panel.mark_raw(path, "failed", error)
        if errors:
            first = next(iter(errors.items()))
            self.selection_status.setText(f"{len(errors)} raw frame(s) failed: {Path(first[0]).name}: {first[1]}")
        if self._raw_queue:
            self._start_raw([])
            return
        if curves:
            self.plot_selected(switch_tab=False)

    def wait_for_raw(self, timeout_ms: int = 30000) -> bool:
        app = QtWidgets.QApplication.instance()
        deadline = QtCore.QDeadlineTimer(timeout_ms)
        while (self._raw_job is not None or self._raw_queue) and not deadline.hasExpired():
            QtCore.QThreadPool.globalInstance().waitForDone(20)
            if app is not None:
                app.processEvents()
        return self._raw_job is None and not self._raw_queue

    def _raw_selection_changed(self) -> None:
        """One raw row selected: show its frames under Detector Images."""
        rows = self.files_panel._selected_raw_rows()
        if len(rows) != 1:
            return
        for detector, path in self.files_panel.selected_raw_files():
            if detector not in self._detectors:
                continue
            try:
                image = read_raw_image(Path(path), self.raw_reducer.dataset_path)
            except (OSError, KeyError):
                continue
            self.update_detector_image(detector, image, {"source_path": path, "mask": self.raw_reducer.mask_for(detector)})

    def _raw_frame_series(self, detector: str) -> tuple[str, FrameSeries]:
        curves, missing = self._raw_selection((detector,))
        if missing:
            self._start_raw(missing)
            raise ValueError("The selected raw frames are being integrated; run QC again when they are plotted.")
        if len(curves) < 2:
            raise ValueError("Select at least two reduced curves for frame-stability QC.")
        q = np.asarray(curves[0].q, dtype=float)
        count = len(curves)
        series = FrameSeries(
            q=np.stack([q] * count),
            intensity=np.stack([interpolate_to_q(curve.q, curve.intensity, q) for curve in curves]),
            sigma=np.stack([interpolate_to_q(curve.q, curve.sigma, q) for curve in curves]),
            frame_index=np.arange(1, count + 1, dtype=int),
            sequence_index=np.arange(1, count + 1, dtype=int),
            energy_index=np.ones(count, dtype=int),
            group_index=np.arange(1, count + 1, dtype=int),
            energy_kev=np.asarray([np.nan if curve.energy_kev is None else curve.energy_kev for curve in curves]),
            monitor_value=np.ones(count, dtype=float),
            source_path=[curve.source_path for curve in curves],
            existing_status=["raw_reduced"] * count,
        )
        return f"{detector} | raw frames ({count})", series

    # ---- background, average, subtract, export -------------------------------

    def set_background_from_selection(self) -> None:
        curves = self._selection_or_message("use as the background")
        if curves is None:
            return
        kinds = [curve.kind for curve in curves]
        repeated = sorted({kind for kind in kinds if kinds.count(kind) > 1})
        if repeated:
            self.selection_status.setText(
                f"Select one background curve per detector ({len(curves)} selected, several {', '.join(repeated)}). "
                "To use their mean, Average them first and pick the average under Processed."
            )
            return
        self.backgrounds.set(curves)
        self._show_background_marks()
        # The background itself is not plotted minus itself: start from an empty selection.
        self._live_selecting = True
        try:
            self.curve_tree.clearSelection()
        finally:
            self._live_selecting = False
        self._follow_selection = set()
        self.files_panel.clear_selection()
        self.processed_panel.clear_selection()
        self.selection_status.setText(f"{self.backgrounds.label()}. Select curves to plot them minus the background.")
        if self.following:
            self._pending_key = self._newest_complete_key()
            self.flush_display()

    def _show_background_marks(self) -> None:
        curves = list(self.backgrounds.slots.values())
        self.files_panel.set_background_records([curve.record for curve in curves if isinstance(curve.record, H5CurveRecord)])
        self.processed_panel.set_background_curves([curve for curve in curves if curve.origin == "processed"])
        self.background_label.setText(self.backgrounds.label())

    def clear_background(self) -> None:
        self.backgrounds.clear()
        self._show_background_marks()
        self._replot()
        self.selection_status.setText("Background cleared.")

    def _factor_changed(self, value: float) -> None:
        self.backgrounds.factor = float(value)
        self.background_label.setText(self.backgrounds.label())
        if not self.backgrounds.is_empty:
            self._replot()

    def average_selection(self) -> None:
        curves = self._selection_or_message("average")
        if curves is None:
            return
        try:
            results = average(curves)
        except AverageError as exc:
            self.selection_status.setText(str(exc))
            return
        self.processed_panel.add(results)
        note = level_note({curve.level for curve in curves}) + header_note(curves)
        self.selection_status.setText(
            f"Averaged {len(curves)} curve(s) into {len(results)} processed curve(s) under Processed.{note}"
        )

    def subtract_and_keep(self) -> None:
        if self.backgrounds.is_empty:
            self.selection_status.setText("Choose a background first (select a curve, then Background).")
            return
        curves = self._selection_or_message("subtract the background from")
        if curves is None:
            return
        kept: list[ViewCurve] = []
        notes: list[str] = []
        already = 0
        for curve in curves:
            if curve.background_label:
                already += 1  # a kept curve: its background is already off
                continue
            background, note = self.backgrounds.for_curve(curve)
            if note and note not in notes:
                notes.append(note)
            if background is None or background is curve:
                continue
            kept.append(replace(subtract(curve, background, self.backgrounds.factor), origin="processed"))
        self.processed_panel.add(kept)
        if already:
            notes.append(f" Skipped {already} curve(s) that already has its background subtracted.")
        levels = {curve.level for curve in curves} | {curve.level for curve in self.backgrounds.slots.values()}
        self.selection_status.setText(
            f"Kept {len(kept)} background-subtracted curve(s) under Processed.{''.join(notes)}{level_note(levels)}"
        )

    def default_export_name(self, curves: list[ViewCurve] | None = None) -> str:
        """The name the export suggests: the selection's sample / output name."""
        if curves is None:
            curves = self.selected_view_curves()
        return default_export_name(curves)

    def export_selection(
        self,
        folder: str | Path | None = None,
        name: str | None = None,
        *,
        same_energy_ok: bool | None = None,
        overwrite_ok: bool | None = None,
    ) -> list[Path]:
        """Write the selected curves as an ASWAXS-format series: energy_NNN_<name>_final.dat in
        ascending energy, plus aswaxs_file_list.txt.

        I is written as plotted but never absolute-scaled: the header carries the CF and thickness,
        which XAnoS applies. *folder* and *name* skip their dialogs; *same_energy_ok* and
        *overwrite_ok* answer the questions (None: ask).
        """
        curves = self._selection_or_message("export")
        if curves is None:
            return []
        # Background subtracted as shown; never CF / thickness scaled (XAnoS applies the header's CF).
        shown, _notes, _unscaled = prepared_curves(curves, self.backgrounds, False)
        energies = [curve_energy(curve) for curve in shown]
        missing = missing_energy_message(shown, energies)
        if missing:
            self.selection_status.setText(missing)
            return []
        groups = same_energy_groups(shown, energies)
        if groups:
            text = same_energy_text(shown, groups, energies)
            if same_energy_ok is None:
                same_energy_ok = self._confirm_same_energy(text)
            if not same_energy_ok:
                self.selection_status.setText("Export cancelled: curves with the same energy are selected.")
                return []
        if folder is None:
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Export ASWAXS format: choose the folder")
            if not folder:
                return []
        if name is None:
            name = self._ask_export_name(default_export_name(shown))
            if not name:
                return []
        folder = Path(folder)
        targets = series_paths(folder, name, len(shown))
        existing = [path for path in targets if path.exists()]
        if existing:
            if overwrite_ok is None:
                stem = targets[0].name[len("energy_001_"):]
                others = sorted(
                    path.name for path in folder.glob(f"energy_*_{stem}") if path not in targets
                ) if folder.is_dir() else []
                extra = (f"\n{len(others)} more file(s) of an earlier export ({others[0]} …) are not replaced "
                         "and are not in the new file list.") if others else ""
                overwrite_ok = self._confirm_overwrite(
                    f"{len(existing)} file(s) of this name already exist in\n{folder}\n"
                    f"(e.g. {existing[0].name}). Overwrite them?{extra}"
                )
            if not overwrite_ok:
                self.selection_status.setText("Export cancelled: the files already exist.")
                return []
        try:
            written = export_aswaxs_series(folder, name, shown, energies)
        except ExportRefused as exc:
            self.selection_status.setText(str(exc))
            return []
        except (OSError, ValueError, RuntimeError) as exc:
            self.selection_status.setText(f"Could not export: {exc}")
            return []
        message = f"Exported {len(written) - 1} curve(s) in ASWAXS format to {folder} (energy_001 … in ascending energy)."
        if self.absolute_check.isChecked():
            message += " Absolute scale is ticked: the files hold the unscaled I, with CF and thickness in the header."
        if groups:
            message += f" {sum(len(group) for group in groups)} curve(s) share an energy."
        self.selection_status.setText(message)
        return written

    def _confirm_same_energy(self, text: str) -> bool:
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        box.setWindowTitle("Curves with the same energy")
        box.setText("Some selected curves have the same energy (within 0.5 eV):")
        box.setInformativeText(
            text + "\n\nContinue writes them all in energy order (equal energies in list order), each with its own number."
        )
        proceed = box.addButton("Continue", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(proceed)
        box.exec()
        return box.clickedButton() is proceed

    def _confirm_overwrite(self, text: str) -> bool:
        answer = QtWidgets.QMessageBox.question(
            self, "Overwrite ASWAXS-format files", text,
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    def _ask_export_name(self, default: str) -> str:
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Export ASWAXS format", "Name (files energy_001_<name>_final.dat, ...):", text=default
        )
        return text.strip() if ok else ""

    def show_metadata(self, path: str, group: str = "") -> None:
        self.metadata_panel.load(path, select=group or None)
        self.tabs.setCurrentWidget(self.metadata_panel)

    def _qc_tab_shown(self, index: int) -> None:
        """The QC tab shows the frame QC stored in the selected analysis file (as the I-q viewer did),
        unless QC was just calculated from Live or raw-frame curves."""
        if self.tabs.widget(index) is not self.qc_widget or not self._qc_file_dirty:
            return
        records = self.files_panel.selected_records() or self.files_panel.curves[:1]
        path = records[0].h5_path if records else None
        if path:
            self._qc_file_dirty = False
            if self.qc_widget.path_edit.text() != str(path):
                self.qc_widget.open_file(Path(path))

    def run_qc(self, detector: str) -> None:
        try:
            live = self.selected_indices((detector,))
            if live or not self.files_panel.selected_raw_files((detector,)):
                label, series = self.store.frame_series(live)
            else:
                label, series = self._raw_frame_series(detector)
            self.qc_widget.set_frame_series(label, series, analyze=True)
        except ValueError as exc:
            self.selection_status.setText(str(exc))
            return
        finally:
            # The QC keeps its own stacked copy; curves read back for it go back to disk.
            self.store.trim_loaded(keep=self._plotted)
        self._qc_file_dirty = False  # keep this QC when the tab is shown again
        self.tabs.setCurrentIndex(2)
        self.selection_status.setText(f"QC calculated from {series.frame_index.size} selected curves.")

    def _style_iq_axis(self) -> None:
        self.curve_axis.set_xscale("log")
        self.curve_axis.set_yscale("log")
        self.curve_axis.set_xlabel(IQ_X_LABEL)
        self.curve_axis.set_ylabel(IQ_Y_LABEL)
        self.curve_axis.grid(True, which="both", color="#d9dde3", linewidth=0.5, alpha=0.75)
