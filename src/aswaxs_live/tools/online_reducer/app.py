from __future__ import annotations

import json
import time
from pathlib import Path
import sys

from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets, Signal, Slot

from aswaxs_live.app.qt_runtime import suppress_glx_warning
from aswaxs_live.app.theme import apply_tool_theme, fit_window_to_available_screen

from aswaxs_live.paths import legacy_settings_file, settings_file

from aswaxs_live.workflows.plan_task import PlanCollector

from .config import DETECTOR_LABELS, MODE_SAXS_WAXS, MODE_SINGLE, OnlineConfig
from .engine import OnlineReductionEngine, ensure_v6_importable
from .session import HISTORY_NAME
from .setup_checks import (
    MASK_FILTER,
    MASK_SUFFIXES,
    DEFAULT_MONITOR,
    MONITOR_CHOICES,
    PAIR_MONITOR,
    monitor_choices,
    PONI_FILTER,
    PONI_SUFFIXES,
    RAW_FILTER,
    check_calibration,
    check_raw_file,
    clean_path,
    endpoint_problem,
    file_problem,
)
from .workspace import OnlineAnalysisWorkspace
from .zmq_receiver import ZmqReceiver, translate_server_path


MODE_CHOICES = ((MODE_SAXS_WAXS, "SAXS + WAXS"), (MODE_SINGLE, "Single detector"))
SINGLE_DETECTOR_CHOICES = (("Pil300K", "SAXS (Pil300K)"), ("Eig1M", "WAXS (Eig1M)"))
SETTINGS_NAME = "online_reducer_settings.json"
# Per-user, so it works from a pip install (site-packages is not a settings folder).
SETTINGS_PATH = settings_file(SETTINGS_NAME)
WINDOW_SETTINGS_GROUP = "online_reducer_window"
# After one detector's stop document, how long to wait for the other's before handing the plan on.
PARTNER_STOP_WAIT_MS = 10000


def load_online_settings(path: Path | None = None, legacy: Path | None = None) -> OnlineConfig:
    """Saved settings; falls back once to the pre-6.2.1 file in the clone root."""
    path = path or SETTINGS_PATH
    legacy = legacy or legacy_settings_file(SETTINGS_NAME)
    return OnlineConfig.load(path if path.is_file() or not legacy.is_file() else legacy)


def path_preview_text(remote: str, local: str) -> str:
    """One-line example of how a server file path is translated (shown under the folder fields)."""
    remote, local = remote.strip(), local.strip()
    if not remote and not local:
        return "Paths from the server are opened as they are."
    if not remote or not local:
        return "\u26a0 Fill in both folders, or leave both empty."
    if ":" in remote or "\\" in remote:
        return "\u26a0 The server data folder is a Linux path starting with /, e.g. /home/chem_epics/chemmat-c51/data."
    example = remote.rstrip("/") + "/<sample>/Eig1M/<sample>_S_0001_0000.h5"
    opened = translate_server_path(example, remote, local)
    return f"Example: server file {example}\n\u2192 opened on this PC as {opened}"


INVALID_STYLE = "border: 1px solid #c0392b;"


class MonitorCombo(QtWidgets.QComboBox):
    """Editable monitor-name drop-down with the QLineEdit text()/setText() calls the window uses."""

    def __init__(self, detector: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.set_choices(MONITOR_CHOICES.get(detector, ()))
        self.setToolTip(
            "Scalar under entry/instrument/NDAttributes that each frame is divided by.\n"
            "Test with Raw File... lists the names found in a real frame."
        )

    def set_choices(self, names) -> None:
        current = self.currentText()
        self.blockSignals(True)
        self.clear()
        self.addItems([str(name) for name in names])
        self.setCurrentText(current)
        self.blockSignals(False)

    def text(self) -> str:
        return self.currentText()

    def setText(self, value: str) -> None:  # noqa: N802 - mirrors QLineEdit
        self.setCurrentText(str(value))


class MainWindow(QtWidgets.QMainWindow):
    enqueue_file = Signal(str, str, object)
    # Both forwarded through the main-thread event queue so they arrive at
    # engine_thread in FIFO order relative to enqueue_file events.
    _forward_plan_started = Signal(str, str)  # detector, scan_id
    _forward_plan_stopped = Signal(str, str)  # detector, scan_id
    # A finished plan for the Dashboard queue (FinishedPlan); only with enable_queue_handoff().
    plan_finished = Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("FrameByFrame Viewer")
        self.config = load_online_settings()
        self.receiver_thread = None
        self.receiver = None
        self.engine_thread = None
        self.engine = None
        self._running = False
        self._stopping = False
        # Per-detector: epoch seconds of last successfully received message.
        self._last_received: dict[str, float] = {}
        # Per-detector: total messages received this session.
        self._message_counts: dict[str, int] = {}
        # Per-detector: endpoint string (set when receiver starts).
        self._endpoints: dict[str, str] = {}
        # Folder of the PONI / mask picked in this session: the other calibration dialogs open there.
        self._session_calibration_dir = ""
        # Latest raw file received (local path): its sample / experiment folder is the data folder.
        self._latest_raw_path = ""
        # Files received per plan, for the Dashboard's "finished plan -> task" (6.26.0).
        self._plan_collector = PlanCollector()
        self._queue_handoff = False
        self.partner_stop_wait_ms = PARTNER_STOP_WAIT_MS
        self._build_ui()
        self._build_menus()
        self._load_config_into_ui()
        self._show_detectors(self.config.detector_keys())
        self._apply_raw_calibrations()
        self._set_running(False)
        # Earlier plans are listed in the background; their curves are read only when plotted.
        QtCore.QTimer.singleShot(0, self.analysis_workspace.load_history)
        apply_tool_theme(self)
        self.start_button.setObjectName("PrimaryActionButton")
        fit_window_to_available_screen(self, (1480, 900), minimum=(980, 640))
        self._restore_window_layout()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(5)

        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(self.main_splitter, 1)
        self.setup_scroll = QtWidgets.QScrollArea()
        self.setup_scroll.setWidgetResizable(True)
        self.setup_scroll.setMinimumWidth(370)
        self.setup_scroll.setMaximumWidth(500)
        self.config_panel = QtWidgets.QWidget()
        self.setup_scroll.setWidget(self.config_panel)
        self.main_splitter.addWidget(self.setup_scroll)
        right = QtWidgets.QWidget()
        self.main_splitter.addWidget(right)
        self.main_splitter.setChildrenCollapsible(True)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([430, 790])

        form_root = QtWidgets.QVBoxLayout(self.config_panel)
        self.run_group = QtWidgets.QGroupBox("Output")
        run_form = QtWidgets.QFormLayout(self.run_group)
        output_note = QtWidgets.QLabel(
            "Each plan's 1-D curves are appended to Extracted/<experiment>/<detector>/*_frames_1d.h5 "
            "next to the raw data; the experiment name is taken from the raw-file folder. "
            "The offline queue reuses these curves instead of integrating the raw images again."
        )
        output_note.setWordWrap(True)
        output_note.setStyleSheet("color: #536273;")
        run_form.addRow(output_note)
        form_root.addWidget(self.run_group)

        mode_group = QtWidgets.QGroupBox("Detector mode")
        mode_form = QtWidgets.QFormLayout(mode_group)
        self.detector_mode = QtWidgets.QComboBox()
        for value, text in MODE_CHOICES:
            self.detector_mode.addItem(text, value)
        self.detector_mode.setToolTip(
            "SAXS + WAXS: listen to both detectors and plot each exposure's SAXS/WAXS pair.\n"
            "Single detector: listen to one detector only; each curve is plotted as soon as it is reduced.\n"
            "Each mode keeps its own endpoint, calibration and monitor settings."
        )
        mode_form.addRow("Mode", self.detector_mode)
        self.mode_note = QtWidgets.QLabel()
        self.mode_note.setWordWrap(True)
        self.mode_note.setStyleSheet("color: #536273;")
        mode_form.addRow(self.mode_note)
        form_root.addWidget(mode_group)

        # SAXS + WAXS settings
        self.pair_group = QtWidgets.QGroupBox("SAXS + WAXS detectors")
        pair_layout = QtWidgets.QVBoxLayout(self.pair_group)
        pair_monitor_form = QtWidgets.QFormLayout()
        self.pair_monitor = MonitorCombo("Pil300K")
        self.pair_monitor.set_choices(monitor_choices(PAIR_MONITOR))
        self.pair_monitor.setToolTip(
            "Monitor that both detectors' frames are divided by. With SAXS and WAXS both in,\n"
            "the SAXS beam-stop diode (SPDS) normalizes both. Test with Raw File... lists\n"
            "the names found in a real frame."
        )
        pair_monitor_form.addRow("Monitor (both detectors)", self.pair_monitor)
        pair_layout.addLayout(pair_monitor_form)
        saxs_box = QtWidgets.QGroupBox("SAXS (Pil300K)")
        saxs_form = QtWidgets.QFormLayout(saxs_box)
        waxs_box = QtWidgets.QGroupBox("WAXS (Eig1M)")
        waxs_form = QtWidgets.QFormLayout(waxs_box)
        pair_layout.addWidget(saxs_box)
        pair_layout.addWidget(waxs_box)
        self.saxs_endpoint = QtWidgets.QLineEdit()
        self.waxs_endpoint = QtWidgets.QLineEdit()
        self.saxs_det_name = QtWidgets.QLineEdit()
        self.saxs_det_name.setPlaceholderText("Pil300K")
        self.waxs_det_name = QtWidgets.QLineEdit()
        self.waxs_det_name.setPlaceholderText("Eig1M")
        saxs_form.addRow("ZMQ endpoint", self.saxs_endpoint)
        saxs_form.addRow("Bluesky detector name", self.saxs_det_name)
        self.pil_poni = self._path_row(saxs_form, "PONI", PONI_FILTER)
        self.pil_mask = self._path_row(saxs_form, "Mask", MASK_FILTER)
        self.pil_test_button = self._test_button(saxs_form, lambda: self._pair_setup("Pil300K"), self.pair_monitor)
        waxs_form.addRow("ZMQ endpoint", self.waxs_endpoint)
        waxs_form.addRow("Bluesky detector name", self.waxs_det_name)
        self.eig_poni = self._path_row(waxs_form, "PONI", PONI_FILTER)
        self.eig_mask = self._path_row(waxs_form, "Mask", MASK_FILTER)
        self.eig_test_button = self._test_button(waxs_form, lambda: self._pair_setup("Eig1M"), self.pair_monitor)
        form_root.addWidget(self.pair_group)

        # Single-detector settings (kept separately from the SAXS + WAXS ones)
        self.single_group = QtWidgets.QGroupBox("Single detector")
        single_form = QtWidgets.QFormLayout(self.single_group)
        self.single_detector = QtWidgets.QComboBox()
        for value, text in SINGLE_DETECTOR_CHOICES:
            self.single_detector.addItem(text, value)
        self.single_detector.setToolTip("Which detector this run uses; it decides the SAXS/WAXS label and table column.")
        self.single_endpoint = QtWidgets.QLineEdit()
        self.single_det_name = QtWidgets.QLineEdit()
        self.single_det_name.setToolTip(
            "Detector name in the Bluesky event field <name>_hdf1_full_file_name."
        )
        single_form.addRow("Detector", self.single_detector)
        single_form.addRow("ZMQ endpoint", self.single_endpoint)
        single_form.addRow("Bluesky detector name", self.single_det_name)
        self.single_poni = self._path_row(single_form, "PONI", PONI_FILTER)
        self.single_mask = self._path_row(single_form, "Mask", MASK_FILTER)
        self.single_monitor = MonitorCombo("Eig1M")
        single_form.addRow("Monitor", self.single_monitor)
        self.single_test_button = self._test_button(single_form, self._single_setup, self.single_monitor)
        single_note = QtWidgets.QLabel(
            "These settings are kept apart from the SAXS + WAXS ones. Empty fields are filled "
            "from that detector's SAXS + WAXS settings when you pick it."
        )
        single_note.setWordWrap(True)
        single_note.setStyleSheet("color: #536273;")
        single_form.addRow(single_note)
        form_root.addWidget(self.single_group)

        zmq_group = QtWidgets.QGroupBox("Raw-file location (Bluesky RunEngine SUB)")
        zmq_form = QtWidgets.QFormLayout(zmq_group)
        self.remote_path_prefix = QtWidgets.QLineEdit()
        self.remote_path_prefix.setPlaceholderText("/home/chem_epics/chemmat-c51/data")
        self.remote_path_prefix.setToolTip(
            "The data folder as the beamline server writes it (a Linux path).\n"
            "Copy the start of a raw-file path from the scan, e.g. /home/chem_epics/chemmat-c51/data.\n"
            "Every file path that starts with this folder is looked up in the folder below instead."
        )
        self.local_path_prefix = QtWidgets.QLineEdit()
        self.local_path_prefix.setPlaceholderText("Y:/")
        self.local_path_prefix.setToolTip(
            "The same folder as this PC sees it: the mapped network drive or share, e.g. Y:/.\n"
            "Below it, the folders must look exactly as on the server (ASWAXS/<user>/...)."
        )
        self.path_help = QtWidgets.QLabel(
            "<b>Where the raw files are.</b> Each scan reports the <i>server</i> path of every file the "
            "detector writes. If this PC reaches the same files through a mapped drive, enter the "
            "server's data folder and the same folder on this PC; the rest of the path stays the same. "
            "Leave both empty if the paths are the same on both computers."
        )
        self.path_help.setWordWrap(True)
        self.path_help.setStyleSheet("color: #536273;")
        self.path_preview = QtWidgets.QLabel()
        self.path_preview.setWordWrap(True)
        self.path_preview.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path_preview.setToolTip("How a raw-file path from the server is turned into the path this PC opens.")
        self.remote_path_prefix.textChanged.connect(self._update_path_preview)
        self.local_path_prefix.textChanged.connect(self._update_path_preview)
        self.zmq_debug = QtWidgets.QCheckBox("Log raw ZMQ frames")
        self.zmq_debug.setToolTip(
            "Print every raw ZMQ frame to the Messages log before parsing. "
            "Useful for diagnosing beamline path or format issues."
        )
        zmq_form.addRow(self.path_help)
        zmq_form.addRow("Server data folder", self.remote_path_prefix)
        zmq_form.addRow("Same folder on this PC", self.local_path_prefix)
        zmq_form.addRow("", self.path_preview)
        zmq_form.addRow("", self.zmq_debug)
        form_root.addWidget(zmq_group)

        self.detector_mode.currentIndexChanged.connect(self._mode_changed)
        self.single_detector.currentIndexChanged.connect(self._single_detector_changed)
        for edit in (self.saxs_endpoint, self.waxs_endpoint, self.single_endpoint):
            edit.setPlaceholderText("tcp://<host>:<port>")
            edit.textChanged.connect(lambda _text, edit=edit: self._mark_endpoint(edit))
        self._single_detector_key = "Eig1M"

        seq_group = QtWidgets.QGroupBox("1-D integration")
        seq_form = QtWidgets.QFormLayout(seq_group)
        self.npt = self._spin(10, 100000)
        self.dataset = QtWidgets.QLineEdit()
        self.dataset.setPlaceholderText("entry/data/data")
        self.dataset.setToolTip("Dataset holding the detector image in each raw HDF5 file.")
        self.npt.setToolTip("Number of q points of each 1-D curve.")
        # Below about half a second a file the detector is still closing is reported as failed.
        self.ready_timeout = QtWidgets.QDoubleSpinBox(); self.ready_timeout.setRange(0.5, 30); self.ready_timeout.setDecimals(1); self.ready_timeout.setSuffix(" s")
        self.ready_timeout.setToolTip(
            "Finished raw files are read immediately. If a file cannot be opened yet because the detector "
            "is still writing it, retry for up to this long before reporting it."
        )
        seq_form.addRow("q bins", self.npt)
        seq_form.addRow("HDF5 dataset", self.dataset); seq_form.addRow("Max wait for unfinished file", self.ready_timeout)
        form_root.addWidget(seq_group)

        form_root.addStretch()
        self.apply_setup_button = QtWidgets.QPushButton("Save && Close Setup")
        self.apply_setup_button.setObjectName("PrimaryActionButton")
        self.apply_setup_button.setMinimumHeight(38)
        self.apply_setup_button.setToolTip("Validate and save these settings, then close the entire setup panel.")
        form_root.addWidget(self.apply_setup_button)

        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(5)
        action_row = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("Start Online 1-D Reduction")
        self.start_button.setMinimumHeight(38)
        self.stop_button = QtWidgets.QPushButton("Stop")
        action_row.addWidget(self.start_button); action_row.addWidget(self.stop_button)
        self.add_to_queue_check = QtWidgets.QCheckBox("Add finished plans to the reduction queue")
        self.add_to_queue_check.setToolTip(
            "When a plan that wrote detector files finishes, add a task for that scan to the Dashboard "
            "queue as Needs Attention: raw files, groups, frames, energies, PONI/mask/monitor and, when a "
            "positions CSV matches the logged positions, names and roles. Nothing runs until you check it."
        )
        self.add_to_queue_check.hide()  # only when opened from the Dashboard
        action_row.addSpacing(12)
        action_row.addWidget(self.add_to_queue_check)
        action_row.addStretch(1)
        right_layout.addLayout(action_row)

        # The list of saved plan files is per user, next to the settings file.
        self.analysis_workspace = OnlineAnalysisWorkspace(self, history_path=settings_file(HISTORY_NAME))
        self.analysis_workspace.calibration_start = self._browse_start
        self.analysis_workspace.calibration_picked = self._remember_calibration_dir
        self.analysis_workspace.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Expanding)
        right_layout.addWidget(self.analysis_workspace, 1)

        status_strip = QtWidgets.QFrame()
        status_strip.setObjectName("ToolStatus")
        status_layout = QtWidgets.QHBoxLayout(status_strip)
        status_layout.setContentsMargins(8, 4, 8, 4)
        self.status_label = QtWidgets.QLabel("Stopped")
        self.progress_labels: dict[str, QtWidgets.QLabel] = {}
        status_layout.addWidget(self.status_label, 1)
        for detector, display_name in (("Pil300K", "SAXS"), ("Eig1M", "WAXS")):
            label = QtWidgets.QLabel(f"{display_name}: idle")
            label.setToolTip(f"{detector}: no endpoint configured yet")
            self.progress_labels[detector] = label
            status_layout.addWidget(label)
        self.log_button = QtWidgets.QToolButton()
        self.log_button.setText("Messages")
        self.log_button.setCheckable(True)
        self.log_button.setChecked(False)
        self.log_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.log_button.setArrowType(QtCore.Qt.ArrowType.UpArrow)
        status_layout.addWidget(self.log_button)
        right_layout.addWidget(status_strip)

        self._status_refresh_timer = QtCore.QTimer(self)
        self._status_refresh_timer.setInterval(3000)
        self._status_refresh_timer.timeout.connect(self._refresh_status_labels)

        self.log_box = QtWidgets.QPlainTextEdit(); self.log_box.setReadOnly(True); self.log_box.setMaximumBlockCount(5000)
        self.log_box.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.log_box.hide()
        right_layout.addWidget(self.log_box)

        self.apply_setup_button.clicked.connect(self.apply_setup_and_hide)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.log_button.toggled.connect(self._set_log_visible)
        self.setup_scroll.hide()
        self.main_splitter.setSizes([0, 1200])

    def _build_menus(self) -> None:
        self.setup_action = QtGui.QAction("Acquisition Setup...", self)
        self.setup_action.setCheckable(True)
        self.setup_action.setShortcut(QtGui.QKeySequence("Ctrl+,"))
        self.setup_action.toggled.connect(self._set_setup_visible)

        workspace = self.analysis_workspace
        file_menu = self.file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open HDF5…", workspace.files_panel.browse_add_files, QtGui.QKeySequence.StandardKey.Open)
        file_menu.addAction("Open Folder…", workspace.files_panel.browse_add_folder)
        file_menu.addAction("Save Processed…", workspace.processed_panel.browse_save)
        file_menu.addSeparator()
        file_menu.addAction(self.setup_action)
        file_menu.addSeparator()
        file_menu.addAction("Close", self.close, QtGui.QKeySequence.StandardKey.Close)

        run_menu = self.run_menu = self.menuBar().addMenu("Run")
        self.start_action = run_menu.addAction("Start Online Reduction", self.start)
        self.stop_action = run_menu.addAction("Stop", self.stop)

        self.messages_action = QtGui.QAction("Messages", self)
        self.messages_action.setCheckable(True)
        self.messages_action.toggled.connect(self.log_button.setChecked)
        self.log_button.toggled.connect(self.messages_action.setChecked)
        view_menu = self.view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self.setup_action)
        view_menu.addAction(self.messages_action)

    def _set_setup_visible(self, visible: bool) -> None:
        self.setup_scroll.setVisible(visible)
        if visible:
            self.main_splitter.setSizes([430, max(600, self.main_splitter.width() - 430)])

    def _set_log_visible(self, visible: bool) -> None:
        self.log_box.setVisible(visible)
        self.log_button.setArrowType(QtCore.Qt.ArrowType.DownArrow if visible else QtCore.Qt.ArrowType.UpArrow)

    def apply_setup_and_hide(self) -> None:
        config = self._config_from_ui()
        if not self._check_before_use(config, "Save"):
            return
        try:
            config.save(SETTINGS_PATH)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Setup not saved", str(exc))
            return
        self.config = config
        self._apply_raw_calibrations()
        self.setup_action.setChecked(False)
        self.status_label.setText("Setup saved. Ready to start online 1-D reduction.")

    def _path_row(self, form: QtWidgets.QFormLayout, label: str, file_filter: str) -> QtWidgets.QLineEdit:
        """Path field with a Browse button limited to *file_filter*; the field is outlined red while unusable."""
        edit = QtWidgets.QLineEdit(); button = QtWidgets.QPushButton("Browse")
        row = QtWidgets.QWidget(); layout = QtWidgets.QHBoxLayout(row); layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1); layout.addWidget(button)
        suffixes, what = (PONI_SUFFIXES, "PONI") if file_filter == PONI_FILTER else (MASK_SUFFIXES, "mask")
        edit.setPlaceholderText(f"{label} file ({', '.join(suffixes)})")

        def browse():
            value, _ = QtWidgets.QFileDialog.getOpenFileName(self, f"Choose {label} file", self._browse_start(edit), file_filter)
            if value:
                edit.setText(value)
                self._remember_calibration_dir(str(Path(value).parent))

        def check(_text=""):
            text = edit.text()
            problem = file_problem(text, suffixes, what) if text.strip() else None
            edit.setStyleSheet(INVALID_STYLE if problem else "")
            edit.setToolTip(problem or clean_path(text))

        button.clicked.connect(browse)
        edit.textChanged.connect(check)
        edit.editingFinished.connect(lambda: edit.setText(clean_path(edit.text())) if edit.text() != clean_path(edit.text()) else None)
        form.addRow(label, row)
        return edit

    _CALIBRATION_SUFFIXES = {".poni", ".msk", ".edf", ".npy"}

    def _browse_start(self, edit: QtWidgets.QLineEdit | None = None) -> str:
        """Where a PONI / mask dialog opens, first that exists:

        1. the folder of a PONI or mask picked in this session (the other files are usually next to it);
        2. the data folder of the latest raw file received: its sample folder, or the folder above
           when the PONI / mask files sit there (the samples of a beamtime share them);
        3. the folder picked last time (remembered across sessions);
        4. the data folder on this PC ("Same folder on this PC");
        5. the folder of the file in this field, else of any other calibration file entered.
        """
        for folder in (self._session_calibration_dir, self._raw_data_folder(), self.config.calibration_dir,
                       clean_path(self.local_path_prefix.text())):
            if folder and Path(folder).expanduser().is_dir():
                return str(Path(folder).expanduser())
        others = [self.pil_poni, self.eig_poni, self.single_poni, self.pil_mask, self.eig_mask, self.single_mask]
        for candidate in ([edit] if edit is not None else []) + others:
            text = clean_path(candidate.text())
            if text and Path(text).expanduser().parent.is_dir():
                return str(Path(text).expanduser().parent)
        return ""

    def _raw_data_folder(self) -> str:
        """Sample folder of the latest raw file, or the folder above it when that one holds PONI / mask files."""
        if not self._latest_raw_path:
            return ""
        folder = Path(self._latest_raw_path).parent
        root = folder.parent if folder.name in DETECTOR_LABELS else folder
        if not root.is_dir():
            return ""
        for candidate in (root, root.parent):
            try:
                if any(p.is_file() and p.suffix.lower() in self._CALIBRATION_SUFFIXES for p in candidate.iterdir()):
                    return str(candidate)
            except OSError:
                continue
        return str(root)

    def _note_raw_file(self, _detector: str, path_str: str, _payload: object) -> None:
        self._latest_raw_path = str(path_str or "")

    def _remember_calibration_dir(self, folder: str) -> None:
        """The other calibration dialogs open in *folder*; it is also kept for the next session.

        Only the folder is written to the settings file: the setup itself is saved by Save / Start.
        """
        self._session_calibration_dir = folder
        self.config.calibration_dir = folder
        try:
            stored = load_online_settings()
            stored.calibration_dir = folder
            stored.save(SETTINGS_PATH)
        except OSError:
            pass

    def _test_button(self, form: QtWidgets.QFormLayout, setup_provider, monitor: MonitorCombo) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton("Test with Raw File...")
        button.setToolTip(
            "Read one raw frame of this detector (read-only) and check it against this setup:\n"
            "dataset, frame size vs mask vs PONI, and the monitor. The monitor list is filled\n"
            "with the names found in the file."
        )
        button.clicked.connect(lambda: self.test_with_raw_file(setup_provider(), monitor))
        form.addRow("", button)
        return button

    def _pair_setup(self, detector: str):
        config = self._config_from_ui()
        config.detector_mode = MODE_SAXS_WAXS
        return config.detector_setup(detector)

    def _single_setup(self):
        config = self._config_from_ui()
        config.detector_mode = MODE_SINGLE
        return config.detector_setup(config.single_detector)

    def test_with_raw_file(self, setup, monitor: MonitorCombo, raw_path: str | None = None) -> None:
        """Check *setup* against one raw frame; offer the file's monitor names in *monitor*."""
        if raw_path is None:
            start = clean_path(self.local_path_prefix.text()) or self._browse_start(self.pil_poni)
            raw_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, f"Choose one {setup.key} raw file", start, RAW_FILTER
            )
            if not raw_path:
                return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            result = check_raw_file(setup, raw_path, self.dataset.text().strip() or "entry/data/data")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if result.monitor_candidates:
            monitor.set_choices(result.monitor_candidates)
        self.last_test_result = result
        lines = [f"\u2716 {text}" for text in result.errors] + [f"\u26a0 {text}" for text in result.warnings]
        lines += [f"\u2022 {text}" for text in result.notes]
        if result.monitor_candidates:
            lines.append("Monitor names in this file: " + ", ".join(result.monitor_candidates))
        title = "Setup test failed" if result.errors else "Setup test passed"
        box = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Icon.Warning if result.errors else QtWidgets.QMessageBox.Icon.Information,
            title, f"{setup.label} ({setup.key}) with {Path(raw_path).name}", parent=self,
        )
        box.setInformativeText("\n".join(lines))
        if not getattr(self, "_suppress_dialogs", False):
            box.exec()

    @staticmethod
    def _spin(low: int, high: int) -> QtWidgets.QSpinBox:
        widget = QtWidgets.QSpinBox(); widget.setRange(low, high); return widget

    def _load_config_into_ui(self) -> None:
        c = self.config
        mapping = [(self.saxs_endpoint,c.saxs_endpoint),(self.waxs_endpoint,c.waxs_endpoint),
                   (self.saxs_det_name,c.saxs_detector_name),(self.waxs_det_name,c.waxs_detector_name),
                   (self.remote_path_prefix,c.remote_path_prefix),(self.local_path_prefix,c.local_path_prefix),
                   (self.pil_poni,c.pil300k_poni),(self.pil_mask,c.pil300k_mask),(self.eig_poni,c.eig1m_poni),(self.eig_mask,c.eig1m_mask),
                   (self.pair_monitor,c.pair_monitor_key),(self.dataset,c.dataset_path)]
        for widget, value in mapping: widget.setText(str(value))
        for widget, value in [(self.single_endpoint, c.single_endpoint), (self.single_det_name, c.single_detector_name),
                              (self.single_poni, c.single_poni), (self.single_mask, c.single_mask),
                              (self.single_monitor, c.single_monitor_key)]:
            widget.setText(str(value))
        self._single_detector_key = c.single_detector if c.single_detector in DETECTOR_LABELS else "Eig1M"
        self.single_monitor.set_choices(MONITOR_CHOICES.get(self._single_detector_key, ()))
        self.single_detector.blockSignals(True)
        self.single_detector.setCurrentIndex(max(0, self.single_detector.findData(self._single_detector_key)))
        self.single_detector.blockSignals(False)
        self.detector_mode.blockSignals(True)
        self.detector_mode.setCurrentIndex(max(0, self.detector_mode.findData(c.detector_mode)))
        self.detector_mode.blockSignals(False)
        self._mode_changed()
        self._update_path_preview()
        self.npt.setValue(c.npt)
        self.ready_timeout.setValue(c.file_ready_timeout_seconds)

    def _update_path_preview(self, *_args) -> None:
        self.path_preview.setText(path_preview_text(self.remote_path_prefix.text(), self.local_path_prefix.text()))

    def _config_from_ui(self) -> OnlineConfig:
        return OnlineConfig(
            sample_name=self.config.sample_name,
            saxs_endpoint=self.saxs_endpoint.text().strip(), waxs_endpoint=self.waxs_endpoint.text().strip(),
            saxs_detector_name=self.saxs_det_name.text().strip() or "Pil300K",
            waxs_detector_name=self.waxs_det_name.text().strip() or "Eig1M",
            remote_path_prefix=clean_path(self.remote_path_prefix.text()),
            local_path_prefix=clean_path(self.local_path_prefix.text()),
            pil300k_poni=clean_path(self.pil_poni.text()), pil300k_mask=clean_path(self.pil_mask.text()),
            eig1m_poni=clean_path(self.eig_poni.text()), eig1m_mask=clean_path(self.eig_mask.text()),
            dataset_path=self.dataset.text().strip(), pair_monitor_key=self.pair_monitor.text().strip(),
            npt=self.npt.value(), file_ready_timeout_seconds=self.ready_timeout.value(),
            calibration_dir=self.config.calibration_dir,
            detector_mode=str(self.detector_mode.currentData()),
            single_detector=str(self.single_detector.currentData()),
            single_endpoint=self.single_endpoint.text().strip(),
            single_detector_name=self.single_det_name.text().strip() or str(self.single_detector.currentData()),
            single_poni=clean_path(self.single_poni.text()), single_mask=clean_path(self.single_mask.text()),
            single_monitor_key=self.single_monitor.text().strip(),
            add_finished_plans_to_queue=self.config.add_finished_plans_to_queue)

    def _check_before_use(self, c: OnlineConfig, action: str) -> bool:
        """Validate, load each PONI and mask, and confirm probable mistakes. False = do not go on."""
        try:
            c.validate()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                results = [check_calibration(setup) for setup in c.detectors()]
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Setup needs attention", str(exc))
            return False
        errors = [text for result in results for text in result.errors]
        if errors:
            QtWidgets.QMessageBox.warning(self, "Setup needs attention", "\n\n".join(errors))
            return False
        warnings = [text for result in results for text in result.warnings] + c.warnings()
        if warnings and not getattr(self, "_suppress_dialogs", False):
            answer = QtWidgets.QMessageBox.question(
                self, "Check the setup", "\n\n".join(warnings) + f"\n\n{action} anyway?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
        return True

    def _mark_endpoint(self, edit: QtWidgets.QLineEdit) -> None:
        problem = endpoint_problem(edit.text()) if edit.text().strip() else None
        edit.setStyleSheet(INVALID_STYLE if problem else "")
        edit.setToolTip(f"ZMQ endpoint {problem}." if problem else "Bluesky RunEngine publisher, tcp://<host>:<port>.")

    def _pair_fields(self, detector: str) -> dict[QtWidgets.QLineEdit, str]:
        """Single-detector field -> the same setting of *detector* in SAXS + WAXS mode."""
        # The monitor is not copied: alone, each detector is normalized by its own beam stop.
        if detector == "Pil300K":
            values = (self.saxs_endpoint.text(), self.saxs_det_name.text() or "Pil300K",
                      self.pil_poni.text(), self.pil_mask.text(), DEFAULT_MONITOR["Pil300K"])
        else:
            values = (self.waxs_endpoint.text(), self.waxs_det_name.text() or "Eig1M",
                      self.eig_poni.text(), self.eig_mask.text(), DEFAULT_MONITOR["Eig1M"])
        fields = (self.single_endpoint, self.single_det_name, self.single_poni, self.single_mask, self.single_monitor)
        return dict(zip(fields, (value.strip() for value in values)))

    def _fill_single_from_pair(self, previous: str | None) -> None:
        """Fill single-detector fields that are empty, or still copies of the previous detector's values."""
        old = self._pair_fields(previous) if previous else {}
        for field, value in self._pair_fields(str(self.single_detector.currentData())).items():
            text = field.text().strip()
            if not text or (previous and text == old.get(field)):
                field.setText(value)

    def _mode_changed(self, *_args) -> None:
        single = self.detector_mode.currentData() == MODE_SINGLE
        self.pair_group.setVisible(not single)
        self.single_group.setVisible(single)
        if single:
            self._fill_single_from_pair(None)
            self.mode_note.setText(
                "One detector: only its endpoint is listened to, only its PONI and mask are needed, "
                "and each curve is plotted as soon as it is reduced."
            )
        else:
            self.mode_note.setText(
                "Both detectors: each exposure's SAXS and WAXS curves are plotted together once both are reduced."
            )
        self._preview_detectors()

    def _single_detector_changed(self, *_args) -> None:
        self.single_monitor.set_choices(MONITOR_CHOICES.get(str(self.single_detector.currentData()), ()))
        self._fill_single_from_pair(self._single_detector_key)
        self._single_detector_key = str(self.single_detector.currentData())
        self._preview_detectors()

    def _ui_detector_keys(self) -> tuple[str, ...]:
        if self.detector_mode.currentData() == MODE_SINGLE:
            return (str(self.single_detector.currentData()),)
        return ("Pil300K", "Eig1M")

    def _preview_detectors(self) -> None:
        """While stopped, show the chosen mode's columns at once (a run switches them at Start)."""
        workspace = getattr(self, "analysis_workspace", None)
        if workspace is None or self._running:
            return
        self._show_detectors(self._ui_detector_keys())

    def _show_detectors(self, detectors: tuple[str, ...]) -> None:
        """Status strip and workspace show only the detectors of the mode being run."""
        for detector, label in self.progress_labels.items():
            label.setVisible(detector in detectors)
        self.analysis_workspace.set_detectors(detectors)

    def start(self) -> None:
        config = self._config_from_ui()
        if not self._check_before_use(config, "Start"):
            return
        try:
            ensure_v6_importable()
            config.save(SETTINGS_PATH)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot start", str(exc)); return
        self.config = config
        self._apply_raw_calibrations()
        self.setup_action.setChecked(False)
        self._show_detectors(self.config.detector_keys())
        mode = "SAXS + WAXS" if self.config.detector_mode == MODE_SAXS_WAXS else (
            f"single detector, {DETECTOR_LABELS[self.config.single_detector]} ({self.config.single_detector})"
        )
        self._append_log(f"Starting online 1-D reduction engine ({mode})...")
        self.engine_thread = QtCore.QThread(self); self.engine = OnlineReductionEngine(self.config)
        self.engine.moveToThread(self.engine_thread); self.engine_thread.started.connect(self.engine.initialize)
        self.engine.log.connect(self._append_log); self.engine.error.connect(self._on_error); self.engine.progress.connect(self._on_progress)
        self.engine.curve_ready.connect(self.analysis_workspace.add_curve)
        self.engine.image_ready.connect(self.analysis_workspace.update_detector_image)
        self.engine.plan_exported.connect(self._on_plan_exported)
        self.engine.detector_reset.connect(self.analysis_workspace.clear_detector)
        self.engine.frame_failed.connect(self.analysis_workspace.mark_failed)
        self.engine.ready.connect(self._start_receiver); self.enqueue_file.connect(self.engine.process_file)
        self._forward_plan_started.connect(self.engine.reset_detector)
        self._forward_plan_stopped.connect(self.engine.finalize_plan)
        self.engine.stopped.connect(self.engine_thread.quit); self.engine_thread.finished.connect(self._on_engine_stopped)
        self.engine_thread.start(); self._set_running(True)

    def _start_receiver(self) -> None:
        setups = self.config.detectors()
        endpoints = {setup.key: setup.endpoint for setup in setups}
        bluesky_names = {setup.key: setup.bluesky_name for setup in setups}
        self._endpoints = dict(endpoints)
        self._last_received.clear()
        self._message_counts.clear()
        self.receiver_thread = QtCore.QThread(self)
        self.receiver = ZmqReceiver(
            endpoints,
            bluesky_names=bluesky_names,
            debug=self.zmq_debug.isChecked(),
            remote_path_prefix=self.config.remote_path_prefix,
            local_path_prefix=self.config.local_path_prefix,
        )
        self.receiver.moveToThread(self.receiver_thread); self.receiver_thread.started.connect(self.receiver.run)
        self.receiver.plan_started.connect(self._forward_plan_started)
        self.receiver.plan_stopped.connect(self._forward_plan_stopped)
        self.receiver.image_received.connect(self.enqueue_file)
        self.receiver.image_received.connect(self._log_received_message)
        self.receiver.image_received.connect(self._note_raw_file)
        self._connect_plan_handoff(self.receiver)
        self.receiver.message_stats.connect(self._on_message_stats)
        self.receiver.status.connect(self._append_log)
        self.receiver.error.connect(self._on_error)
        self.receiver.stopped.connect(self.receiver_thread.quit)
        self.receiver.stopped.connect(self._on_receiver_stopped)
        self.receiver_thread.start()
        for detector, label in self.progress_labels.items():
            label.setVisible(detector in endpoints)
        for detector, endpoint in endpoints.items():
            label = self.progress_labels.get(detector)
            if label is not None:
                label.setToolTip(endpoint)
        self._status_refresh_timer.start()
        self.status_label.setText("Listening and reducing")

    # ---------------------------------------------------------------- finished plan -> Dashboard queue

    def _connect_plan_handoff(self, receiver: ZmqReceiver) -> None:
        receiver.run_started.connect(self._plan_run_started)
        receiver.image_received.connect(self._plan_file_received)
        receiver.run_stopped.connect(self._plan_run_stopped)

    def enable_queue_handoff(self) -> None:
        """Opened from the Dashboard: offer the check box (state remembered between sessions)."""
        self._queue_handoff = True
        self.add_to_queue_check.blockSignals(True)
        self.add_to_queue_check.setChecked(bool(self.config.add_finished_plans_to_queue))
        self.add_to_queue_check.blockSignals(False)
        self.add_to_queue_check.toggled.connect(self._remember_add_to_queue)
        self.add_to_queue_check.show()

    def _remember_add_to_queue(self, checked: bool) -> None:
        self.config.add_finished_plans_to_queue = bool(checked)
        saved = load_online_settings(SETTINGS_PATH)  # the saved setup, not unsaved edits in the form
        saved.add_finished_plans_to_queue = bool(checked)
        try:
            saved.save(SETTINGS_PATH)
        except OSError as exc:
            self._append_log(f"Could not remember the queue check box: {exc}")

    def _plan_run_started(self, detector: str, scan_id: str, run_uid: str = "") -> None:
        key = self._plan_collector.start(detector, scan_id, run_uid)
        if key is not None:  # the previous plan's stop document never came
            self._hand_on_plan(key)

    def _plan_file_received(self, detector: str, path_str: str, _payload: object = None) -> None:
        self._plan_collector.add_file(detector, path_str)

    def _plan_run_stopped(self, detector: str, scan_id: str, info: object = None) -> None:
        key = self._plan_collector.stop(detector, scan_id, info if isinstance(info, dict) else {})
        if self._plan_collector.complete(key, self.config.detector_keys()):
            self._hand_on_plan(key)
        else:  # the other detector's stop may still come; hand on what there is after a while
            timer = QtCore.QTimer(self)  # a child: it goes with the window
            timer.setSingleShot(True)
            timer.timeout.connect(lambda key=key: self._hand_on_plan(key))
            timer.timeout.connect(timer.deleteLater)
            timer.start(self.partner_stop_wait_ms)

    def _hand_on_plan(self, key: str) -> None:
        plan = self._plan_collector.pop(key)
        if plan is None or not self._queue_handoff or not self.add_to_queue_check.isChecked():
            return
        if not any(plan.files.values()):
            return  # nothing saved (alignment scan)
        plan.setup = self._queue_setup()
        self._append_log(f"Plan S{plan.scan_id or '?'} finished: handed to the Dashboard queue")
        self.plan_finished.emit(plan)

    def _queue_setup(self) -> dict[str, dict[str, str]]:
        """PONI / mask / monitor per detector from the online setup (the running one, else the saved)."""
        c = self.config
        setup = {
            "Pil300K": {"poni": c.pil300k_poni, "mask": c.pil300k_mask, "monitor": c.pair_monitor_key},
            "Eig1M": {"poni": c.eig1m_poni, "mask": c.eig1m_mask, "monitor": c.pair_monitor_key},
        }
        for detector in c.detectors():
            setup[detector.key] = {"poni": detector.poni, "mask": detector.mask, "monitor": detector.monitor_key}
        return setup

    def _on_receiver_stopped(self) -> None:
        """The listener ended without Stop (endpoint refused, socket error): stop the engine too."""
        if self._running and not self._stopping:
            self._append_log("The ZMQ listener stopped by itself; stopping the reduction.")
            self.stop()

    def stop(self) -> None:
        if self._stopping or not self._running:
            return
        self._stopping = True
        self._status_refresh_timer.stop()
        if self.receiver: self.receiver.stop()
        if self.engine:
            # Files still queued for the engine are skipped (their raw data is
            # untouched; the offline queue integrates any file without a 1-D row).
            self.engine.request_stop()
            QtCore.QMetaObject.invokeMethod(self.engine, "shutdown", QtCore.Qt.ConnectionType.QueuedConnection)
        self._append_log("Stop requested; closing the plan's 1-D files")
        self.stop_button.setEnabled(False)
        self.status_label.setText("Stopping and finalizing outputs...")

    def _on_engine_stopped(self) -> None:
        self._append_log("Online reduction stopped cleanly")
        self._set_running(False)

    def _set_running(self, running: bool) -> None:
        self._running = running
        self._stopping = False
        self.start_button.setEnabled(not running); self.stop_button.setEnabled(running); self.config_panel.setEnabled(not running)
        self.start_action.setEnabled(not running)
        if hasattr(self, "stop_action"):
            self.stop_action.setEnabled(running)
        self.setup_action.setToolTip(
            "Show setup values (read-only while reduction is running)."
            if running else "Show or hide acquisition and detector settings."
        )
        if not running: self.status_label.setText("Stopped")

    def _on_plan_exported(self, detector: str, paths: list) -> None:
        label = "SAXS" if detector == "Pil300K" else "WAXS"
        self.status_label.setText(f"{label} plan saved — 1-D curves: {Path(paths[0]).name}")
        self._append_log(f"[{label}] Plan 1-D curves saved:\n" + "\n".join(str(p) for p in paths))

    def _log_received_message(self, detector: str, path_str: str, payload: object) -> None:
        if not self.log_box.isVisible():
            return
        display = "SAXS" if detector == "Pil300K" else "WAXS"
        self.log_box.appendPlainText(f"[{display}] {Path(path_str).name}")

    def _append_log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    def _on_error(self, text: str) -> None:
        self._append_log("ERROR: " + text)
        self.status_label.setText(f"Error: {text[:120]}")
        if not self.log_box.isVisible():
            self.log_button.setChecked(True)

    def _on_message_stats(self, detector: str, count: int, endpoint: str) -> None:
        self._last_received[detector] = time.monotonic()
        self._message_counts[detector] = count
        label = self.progress_labels.get(detector)
        if label is not None:
            display_name = "SAXS" if detector == "Pil300K" else "WAXS"
            label.setText(f"{display_name}: {count} received | just now")

    def _refresh_status_labels(self) -> None:
        now = time.monotonic()
        for detector, label in self.progress_labels.items():
            if detector not in self._endpoints:
                continue
            display_name = "SAXS" if detector == "Pil300K" else "WAXS"
            count = self._message_counts.get(detector, 0)
            last = self._last_received.get(detector)
            if last is None:
                endpoint = self._endpoints.get(detector, "")
                label.setText(f"{display_name}: listening" + (f" ({endpoint})" if endpoint else ""))
            else:
                elapsed = int(now - last)
                if elapsed < 5:
                    age = "just now"
                elif elapsed < 60:
                    age = f"{elapsed}s ago"
                else:
                    age = f"{elapsed // 60}m ago"
                label.setText(f"{display_name}: {count} received | last: {age}")

    def _on_progress(self, detector: str, sequence: int, energy: int, group: int, frame: int) -> None:
        display_name = "SAXS" if detector == "Pil300K" else "WAXS"
        count = self._message_counts.get(detector, sequence)
        last = self._last_received.get(detector)
        label = self.progress_labels.get(detector)
        if label is not None:
            age = "just now" if last is not None and (time.monotonic() - last) < 5 else ""
            suffix = f" | last: {age}" if age else ""
            label.setText(f"{display_name}: {count} received{suffix}")

    def _restore_window_layout(self) -> None:
        settings = QtCore.QSettings()
        settings.beginGroup(WINDOW_SETTINGS_GROUP)
        geometry = settings.value("geometry")
        splitter_state = settings.value("workspace_splitter")
        list_state = settings.value("list_splitter")
        active_tab = settings.value("active_tab", 0, type=int)
        browser_visible = settings.value("browser_visible", True, type=bool)
        image_range = settings.value("image_range", "")
        image_mask = settings.value("image_mask", "")
        settings.endGroup()
        for text, restore in (
            (image_range, self.analysis_workspace.restore_image_range_state),
            (image_mask, self.analysis_workspace.restore_image_mask_state),
        ):
            if text:
                try:
                    restore(json.loads(str(text)))
                except ValueError:
                    pass
        if geometry:
            self.restoreGeometry(geometry)
        if splitter_state:
            self.analysis_workspace.splitter.restoreState(splitter_state)
        if list_state:
            self.analysis_workspace.list_splitter.restoreState(list_state)
        self.analysis_workspace.tabs.setCurrentIndex(max(0, min(active_tab, self.analysis_workspace.tabs.count() - 1)))
        self.analysis_workspace.browser_button.setChecked(browser_visible)

    def _save_window_layout(self) -> None:
        settings = QtCore.QSettings()
        settings.beginGroup(WINDOW_SETTINGS_GROUP)
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("workspace_splitter", self.analysis_workspace.splitter.saveState())
        settings.setValue("list_splitter", self.analysis_workspace.list_splitter.saveState())
        settings.setValue("active_tab", self.analysis_workspace.tabs.currentIndex())
        settings.setValue("browser_visible", self.analysis_workspace.browser_button.isChecked())
        settings.setValue("image_range", json.dumps(self.analysis_workspace.image_range_state()))
        settings.setValue("image_mask", json.dumps(self.analysis_workspace.image_mask_state()))
        settings.endGroup()

    def _apply_raw_calibrations(self) -> None:
        """Raw frames opened in the viewer are integrated with this setup's PONI/mask."""
        c = self.config
        calibrations = {"Pil300K": (c.pil300k_poni, c.pil300k_mask), "Eig1M": (c.eig1m_poni, c.eig1m_mask)}
        if c.detector_mode == MODE_SINGLE and c.single_detector in calibrations:
            calibrations[c.single_detector] = (c.single_poni, c.single_mask)
        self.analysis_workspace.set_raw_calibrations(calibrations, npt=c.npt, dataset_path=c.dataset_path)

    def open_files(self, paths) -> None:
        """Add HDF5 files or folders to the Files list (frames_1d files go to Live)."""
        self.analysis_workspace.files_panel.add_files([Path(path) for path in paths])

    def open_metadata_tab(self, path: Path | str | None = None) -> None:
        workspace = self.analysis_workspace
        if path is not None:
            workspace.show_metadata(str(path))
        else:
            workspace.tabs.setCurrentWidget(workspace.metadata_panel)

    def _confirm_unsaved_processed(self) -> bool:
        panel = self.analysis_workspace.processed_panel
        if not (panel.unsaved and panel.curves):
            return True
        buttons = (
            QtWidgets.QMessageBox.StandardButton.Save
            | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        answer = QtWidgets.QMessageBox.question(
            self,
            "Unsaved processed curves",
            f"{len(panel.curves)} processed curve(s) are not saved. Save them before closing?",
            buttons,
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Save:
            panel.browse_save()
            return not panel.unsaved
        return answer == QtWidgets.QMessageBox.StandardButton.Discard

    def _ask_close_running(self, can_hide: bool) -> str:
        """'stop', 'hide' or 'cancel' for closing while the live reduction runs."""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setWindowTitle("Online reduction is running")
        box.setText("The online 1-D reduction is still running.")
        box.setInformativeText(
            "Keep it running and only hide this window (open it again from the Dashboard), "
            "or stop the reduction and close?" if can_hide else "Stop the reduction and close?"
        )
        hide = box.addButton("Keep Running", QtWidgets.QMessageBox.ButtonRole.AcceptRole) if can_hide else None
        stop = box.addButton("Stop and Close", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(hide or stop)
        box.exec()
        clicked = box.clickedButton()
        if hide is not None and clicked is hide:
            return "hide"
        return "stop" if clicked is stop else "cancel"

    def closeEvent(self, event) -> None:
        if self._running and not self._stopping:
            # Opened from the Dashboard (Ctrl+I) the window is easy to close like the old viewer
            # dialog: that must not end a live scan's reduction without asking.
            others = [w for w in QtWidgets.QApplication.topLevelWidgets()
                      if w is not self and w.isVisible() and w.isWindow() and not isinstance(w, QtWidgets.QMenu)]
            choice = self._ask_close_running(bool(others))
            if choice != "stop":
                event.ignore()
                if choice == "hide":
                    self._save_window_layout()
                    self.hide()
                return
        if not self._confirm_unsaved_processed():
            event.ignore()
            return
        self._status_refresh_timer.stop()
        self._save_window_layout()
        if self.receiver is not None:
            self.receiver.stop()
        if self.receiver_thread is not None and self.receiver_thread.isRunning():
            self.receiver_thread.wait(2000)
        if self.engine is not None and self.engine_thread is not None and self.engine_thread.isRunning():
            self.engine.request_stop()  # queued files return at once instead of being reduced
            QtCore.QMetaObject.invokeMethod(self.engine, "shutdown", QtCore.Qt.ConnectionType.BlockingQueuedConnection)
            self.engine_thread.quit()
            self.engine_thread.wait(5000)
        event.accept()


def main() -> int:
    suppress_glx_warning()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("FrameByFrame Viewer")
    app.setOrganizationName("ChemMatCARS")
    window = MainWindow(); window.show()
    return app.exec()
