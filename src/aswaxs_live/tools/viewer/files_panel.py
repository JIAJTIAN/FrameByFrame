"""The Files list: any HDF5 the user opens, listed by what it is.

analysis.h5 files (and any layout ``discover_iq_curves`` understands) are shown
as the I-q viewer's section tree: final results, references, processing steps,
original group averages. frames_1d plan files are handed to the Live list,
Processed files to the Processed list, and raw detector frames to the raw-frame
reducer. Files are opened read-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets, Signal

from aswaxs_live.reduction.frame_curves import FRAME_CURVES_GROUP, curve_file_lock
from aswaxs_live.reduction.xanos_export import xanos_curve_header_info
from aswaxs_live.tools.iq_viewer.viewer import (
    CURVE_CATEGORIES,
    CURVE_INDEX_ROLE,
    H5_FILTER,
    ITEM_TEXT_ROLE,
    NODE_PATH_ROLE,
    NODE_PATH_SEPARATOR,
    SOURCE_FILTERS,
    H5CurveRecord,
    _curve_matches_source,
    _file_prefixes,
    _fold_single_curve_nodes,
    _is_final_record,
    _label_node_counts,
    _read_curve_from_h5_path,
    _record_key,
    _tree_node,
    _unique_paths,
    _with_file_labels,
    curve_cf_thickness,
    curve_tree_place,
    discover_iq_curves,
)
from aswaxs_live.tools.viewer.curves import LEVEL_ANALYSIS, ViewCurve
from aswaxs_live.tools.viewer.file_kind import (
    FILE_ANALYSIS,
    FILE_FRAMES_1D,
    FILE_PROCESSED,
    FILE_RAW,
    FILE_UNKNOWN,
    PROCESSED_ATTR,
    RAW_DATASET_PATH,
)
from aswaxs_live.tools.viewer.processed_file import load_processed
from aswaxs_live.tools.online_reducer.session import pair_key
from aswaxs_live.tools.viewer.raw_frames import detector_for_raw

ANALYSIS_PATTERNS = ("*_analysis.h5", "*_analysis.hdf5", "analysis.h5", "analysis.hdf5")
DETECTOR_FOLDERS = ("Pil300K", "Eig1M")
VIEW_CACHE_LIMIT = 400  # Files curves kept read for the live redraws
RAW_COLUMNS = {"Pil300K": 1, "Eig1M": 2}
RAW_PATH_ROLE = QtCore.Qt.ItemDataRole.UserRole + 10  # {detector: path} of a raw row


@dataclass
class LoadResult:
    curves: list[H5CurveRecord] = field(default_factory=list)
    analysis: list[Path] = field(default_factory=list)
    frames_1d: list[Path] = field(default_factory=list)
    processed: list[ViewCurve] = field(default_factory=list)
    processed_files: list[Path] = field(default_factory=list)
    raw: list[Path] = field(default_factory=list)
    unknown: list[tuple[Path, str]] = field(default_factory=list)


def expand_paths(path: Path) -> list[Path]:
    """The HDF5 files a file or folder stands for.

    A file: itself, plus the per-detector analysis files next to it (as the I-q
    viewer always did). A folder: every analysis file below it; a folder without
    any is taken as a raw-data folder: its own HDF5 files and those of its
    Pil300K / Eig1M subfolders.
    """
    if path.is_file():
        paths = [path]
        for detector in DETECTOR_FOLDERS:
            detector_dir = path.parent / detector
            if detector_dir.is_dir():
                for pattern in ANALYSIS_PATTERNS[:2]:
                    paths.extend(sorted(detector_dir.glob(pattern)))
        return _unique_paths(paths)
    found: list[Path] = []
    for pattern in ANALYSIS_PATTERNS:
        found.extend(sorted(path.rglob(pattern)))
    if found:
        return _unique_paths(found)
    raw = sorted(path.glob("*.h5")) + sorted(path.glob("*.hdf5"))
    for detector in DETECTOR_FOLDERS:
        if (path / detector).is_dir():
            raw.extend(sorted((path / detector).glob("*.h5")))
    return _unique_paths(raw)


def _mtime_ns(path: Path) -> int | None:
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return None


def read_h5_file(path: Path, result: LoadResult) -> None:
    """Sort one file into *result* (opened read-only)."""
    try:
        # A frames_1d file may be the one the live engine appends to: take its writer's lock.
        with curve_file_lock(path), h5py.File(path, "r") as handle:
            if FRAME_CURVES_GROUP in handle:
                result.frames_1d.append(path)
                return
            if int(handle.attrs.get(PROCESSED_ATTR, 0) or 0) == 1:
                kind = FILE_PROCESSED
            else:
                image = handle.get(RAW_DATASET_PATH)
                if isinstance(image, h5py.Dataset) and image.ndim >= 2:
                    result.raw.append(path)
                    return
                curves = discover_iq_curves(handle, source_path=path)
                if curves:
                    result.curves.extend(curves)
                    result.analysis.append(path)
                    return
                kind = FILE_UNKNOWN
    except OSError as exc:
        result.unknown.append((path, f"cannot read this file as HDF5 ({exc})"))
        return
    if kind == FILE_PROCESSED:
        result.processed.extend(load_processed(path))
        result.processed_files.append(path)
        return
    result.unknown.append((path, "no I(q) curves, frames_1d rows or detector image found"))


class FilesLoadWorker(QtCore.QThread):
    completed = Signal(object)  # LoadResult
    failed = Signal(str)

    def __init__(self, paths: list[Path], parent: QtCore.QObject | None = None, skip: set[Path] | None = None) -> None:
        super().__init__(parent)
        self.paths = list(paths)
        self.skip = set(skip or ())

    def run(self) -> None:
        result = LoadResult()
        try:
            files: list[Path] = []
            for path in self.paths:
                if not path.exists():
                    raise FileNotFoundError(f"HDF5 file/folder does not exist: {path}")
                files.extend(expand_paths(path))
            for path in _unique_paths(files):
                if path.resolve() in self.skip:
                    continue
                read_h5_file(path, result)
        except Exception as exc:  # noqa: BLE001 - pass filesystem/HDF5 failures back to the GUI.
            self.failed.emit(str(exc))
            return
        self.completed.emit(result)


def curve_kind(record: H5CurveRecord) -> str:
    if _curve_matches_source(record, "combined"):
        return "Combined"
    if _curve_matches_source(record, "saxs"):
        return "SAXS"
    if _curve_matches_source(record, "waxs"):
        return "WAXS"
    return "Combined"  # analysis.h5 curves without a detector name are the merged results


class FilesPanel(QtWidgets.QWidget):
    """Files opened by the user; analysis.h5 curves in the I-q viewer's section tree."""

    selection_changed = Signal()
    activated = Signal()  # double-click on a curve: plot
    status = Signal(str)
    plan_files_opened = Signal(list)  # frames_1d plan files -> Live list
    processed_opened = Signal(list)  # ViewCurves of Processed files -> Processed list
    raw_files_found = Signal(list)  # raw detector frames (str paths)
    metadata_requested = Signal(str, str)  # h5 path, group to select

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.curves: list[H5CurveRecord] = []
        # Curves without the file prefix, index-aligned with self.curves.
        self._base_curves: list[H5CurveRecord] = []
        self.sources: list[Path] = []  # files/folders opened or added, in order
        self._removed_files: set[Path] = set()
        self._removed_curve_keys: set[tuple[str, str, int | None]] = set()
        self.background_keys: set[tuple[str, str, int | None]] = set()
        self.h5_load_worker: FilesLoadWorker | None = None
        self.last_status = ""
        self._raw_rows: dict[tuple[str, str], QtWidgets.QTreeWidgetItem] = {}
        self._raw_groups: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._build_ui()
        self.raw_files_found.connect(self.add_raw_files)

    # ---- layout -------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        files_row = QtWidgets.QHBoxLayout()
        self.files_label = QtWidgets.QLabel("No HDF5 loaded")
        self.files_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.open_button = QtWidgets.QToolButton()
        self.open_button.setText("Open…")
        self.open_button.setToolTip(
            "Add HDF5 files or a folder: analysis.h5 results, frames_1d plan files (listed under Live),\n"
            "saved Processed files (listed under Processed) and raw detector frames."
        )
        self.open_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        open_menu = QtWidgets.QMenu(self.open_button)
        open_menu.addAction("HDF5 Files…", self.browse_add_files)
        open_menu.addAction("Folder…", self.browse_add_folder)
        open_menu.addSeparator()
        open_menu.addAction("Reload", self.reload)
        self.open_button.setMenu(open_menu)
        self.remove_button = QtWidgets.QToolButton()
        self.remove_button.setText("Remove")
        self.remove_button.setToolTip("Take curves out of the list (the HDF5 files on disk are not changed).")
        self.remove_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        remove_menu = QtWidgets.QMenu(self.remove_button)
        remove_menu.addAction("Selected curves", self.remove_selected_curves)
        remove_menu.addAction("Whole HDF5 file(s) of the selected curves", self.remove_selected_files)
        self.remove_button.setMenu(remove_menu)
        files_row.addWidget(self.files_label, 1)
        files_row.addWidget(self.open_button)
        files_row.addWidget(self.remove_button)
        layout.addLayout(files_row)

        filter_row = QtWidgets.QHBoxLayout()
        self.source_combo = QtWidgets.QComboBox()
        for label, value in SOURCE_FILTERS:
            self.source_combo.addItem(label, value)
        self.source_combo.currentIndexChanged.connect(lambda _index: self._refill_curve_list())
        self.filter_edit = QtWidgets.QLineEdit()
        self.filter_edit.setPlaceholderText("Filter, e.g. final, stitched, group_05")
        self.filter_edit.textChanged.connect(lambda _text: self._refill_curve_list())
        filter_row.addWidget(self.source_combo)
        filter_row.addWidget(self.filter_edit, 1)
        layout.addLayout(filter_row)

        self.curve_list = QtWidgets.QTreeWidget()
        self.curve_list.setHeaderHidden(True)
        self.curve_list.setColumnCount(1)
        self.curve_list.setUniformRowHeights(True)
        self.curve_list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.curve_list.setToolTip(
            "Curves grouped by what they are: final results first, then the solvent / empty / air\n"
            "references, the processing steps and the original group averages.\n"
            "Select a group heading to use every curve in it."
        )
        self.curve_list.itemSelectionChanged.connect(self.selection_changed)
        self.curve_list.itemDoubleClicked.connect(
            lambda item, _column=0: self.activated.emit() if item.data(0, CURVE_INDEX_ROLE) is not None else None
        )
        self.curve_list.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.curve_list.customContextMenuRequested.connect(self._show_curve_list_menu)
        delete_shortcut = QtGui.QShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Delete), self.curve_list)
        delete_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        delete_shortcut.activated.connect(self.remove_selected_curves)
        layout.addWidget(self.curve_list, 1)

        # Which detector a raw file belongs to; the workspace swaps in its reducer's check, which
        # also compares the image size with the calibrated masks when no name decides it.
        self.raw_detector = detector_for_raw
        self._view_cache: dict[tuple, tuple[int, ViewCurve]] = {}
        self._loaded_stamps: dict[Path, int | None] = {}  # file -> mtime when its curves were read
        self.read_note = ""
        self.raw_tree = QtWidgets.QTreeWidget()
        self.raw_tree.setColumnCount(3)
        self.raw_tree.setHeaderLabels(["Raw frame", "SAXS", "WAXS"])
        self.raw_tree.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.raw_tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.raw_tree.setTextElideMode(QtCore.Qt.TextElideMode.ElideLeft)
        self.raw_tree.setIndentation(12)
        self.raw_tree.setToolTip(
            "Raw detector frames, SAXS and WAXS paired by file name. Plotting integrates them with the\n"
            "online setup's PONI/mask (or uses the online reducer's frames_1d row) and caches the curve on this PC."
        )
        raw_header = self.raw_tree.header()
        raw_header.setStretchLastSection(False)
        raw_header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            raw_header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.raw_tree.itemSelectionChanged.connect(self.selection_changed)
        self.raw_tree.itemDoubleClicked.connect(lambda _item, _column: self.activated.emit())
        raw_delete = QtGui.QShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Delete), self.raw_tree)
        raw_delete.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        raw_delete.activated.connect(self.remove_selected_raw)
        self.raw_tree.hide()
        layout.addWidget(self.raw_tree, 1)

    # ---- raw frames ---------------------------------------------------------

    def add_raw_files(self, paths: list) -> None:
        """List raw frames: one node per experiment folder, SAXS/WAXS of one exposure on one row."""
        for text in paths:
            path = Path(text)
            detector = self.raw_detector(path) or "Pil300K"
            folder = path.parent.parent if path.parent.name in DETECTOR_FOLDERS else path.parent
            group = self._raw_groups.get(str(folder))
            if group is None:
                group = self._raw_groups[str(folder)] = QtWidgets.QTreeWidgetItem([folder.name, "", ""])
                group.setToolTip(0, str(folder))
                self.raw_tree.addTopLevelItem(group)
                group.setExpanded(True)
            key = (str(folder), pair_key(str(path)))
            row = self._raw_rows.get(key)
            if row is None:
                row = self._raw_rows[key] = QtWidgets.QTreeWidgetItem([path.name, "", ""])
                row.setData(0, RAW_PATH_ROLE, {})
                group.addChild(row)
            files = dict(row.data(0, RAW_PATH_ROLE) or {})
            files[detector] = str(path)
            row.setData(0, RAW_PATH_ROLE, files)
            row.setText(RAW_COLUMNS[detector], "not reduced")
            row.setToolTip(RAW_COLUMNS[detector], str(path))
        for number in range(self.raw_tree.topLevelItemCount()):
            group = self.raw_tree.topLevelItem(number)
            group.setText(0, f"{Path(group.toolTip(0)).name}  ({group.childCount()})")
        self.raw_tree.setVisible(bool(self._raw_rows))

    def _selected_raw_rows(self) -> list[QtWidgets.QTreeWidgetItem]:
        chosen = {id(item) for item in self.raw_tree.selectedItems()}
        rows = []
        for number in range(self.raw_tree.topLevelItemCount()):
            group = self.raw_tree.topLevelItem(number)
            whole = id(group) in chosen
            for child in range(group.childCount()):
                row = group.child(child)
                if whole or id(row) in chosen:
                    rows.append(row)
        return rows

    def selected_raw_files(self, detectors: tuple[str, ...] | None = None) -> list[tuple[str, str]]:
        """(detector, path) of the selected raw rows, SAXS first then WAXS."""
        found: list[tuple[str, str]] = []
        for detector in RAW_COLUMNS:
            if detectors is not None and detector not in detectors:
                continue
            for row in self._selected_raw_rows():
                path = (row.data(0, RAW_PATH_ROLE) or {}).get(detector)
                if path:
                    found.append((detector, path))
        return found

    def mark_raw(self, path: str, text: str, tooltip: str = "") -> None:
        for row in self._raw_rows.values():
            for detector, value in (row.data(0, RAW_PATH_ROLE) or {}).items():
                if value == path:
                    row.setText(RAW_COLUMNS[detector], text)
                    row.setToolTip(RAW_COLUMNS[detector], f"{path}\n{tooltip}".strip())

    def remove_selected_raw(self) -> None:
        rows = self._selected_raw_rows()
        for row in rows:
            parent = row.parent()
            parent.removeChild(row)
        self._raw_rows = {key: row for key, row in self._raw_rows.items() if row not in rows}
        for number in reversed(range(self.raw_tree.topLevelItemCount())):
            group = self.raw_tree.topLevelItem(number)
            if group.childCount() == 0:
                self.raw_tree.takeTopLevelItem(number)
                self._raw_groups = {key: item for key, item in self._raw_groups.items() if item is not group}
        self.raw_tree.setVisible(bool(self._raw_rows))
        if rows:
            self._say(f"Removed {len(rows)} raw frame row(s) from the list.")
        self.selection_changed.emit()

    def _say(self, text: str) -> None:
        self.last_status = text
        self.status.emit(text)

    # ---- opening ------------------------------------------------------------

    def _start_folder(self) -> str:
        return str(Path(self.sources[-1]).parent) if self.sources else str(Path.home())

    def browse_add_files(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open HDF5 files", self._start_folder(), H5_FILTER)
        if paths:
            self.add_files([Path(path) for path in paths])

    def browse_add_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open every HDF5 in a folder", self._start_folder())
        if folder:
            self.add_files([Path(folder)])

    def open_file(self, path: Path | str) -> None:
        """Replace the list with *path* (a file or folder)."""
        if self.h5_load_worker is not None:
            self._say("An HDF5 file is already being read; open more when it has finished.")
            return
        self.sources = [Path(path)]
        self._removed_files = set()
        self._removed_curve_keys = set()
        self.curve_list.clear()
        self.curves, self._base_curves = [], []
        self._view_cache.clear()
        self._start_load(self.sources, append=False)

    def reload(self) -> None:
        """Read every opened file or folder again (removed curves come back; removed files stay out)."""
        if self.h5_load_worker is not None:
            self._say("An HDF5 file is already being read. The viewer remains responsive while it finishes.")
            return
        if not self.sources:
            return
        self._removed_curve_keys = set()
        self.curve_list.clear()
        self.curves, self._base_curves = [], []
        self._view_cache.clear()
        self._start_load(self.sources, append=False)

    def add_files(self, paths: list[Path]) -> None:
        """Add files/folders; curves already listed keep their place."""
        if self.h5_load_worker is not None:
            self._say("An HDF5 file is already being read; add more when it has finished.")
            return
        paths = [Path(path) for path in paths]
        added = [path.resolve() for path in paths]
        self._removed_files = {
            path for path in self._removed_files if not any(path == root or root in path.parents for root in added)
        }
        loaded = self._loaded_h5_files()
        # A listed file written again since it was read (a re-run task): drop its old curves, read it again.
        changed = {path for path in loaded if _mtime_ns(path) != self._loaded_stamps.get(path)}
        if changed:
            self._base_curves = [c for c in self._base_curves if Path(c.h5_path or "").resolve() not in changed]
            self.curves = _with_file_labels(self._base_curves)
            self._view_cache.clear()
            loaded -= changed
        new = [path for path in paths if path.is_dir() or path.resolve() not in loaded]
        if not new:
            self._say("Those HDF5 files are already in the list.")
            return
        self.sources.extend(path for path in new if path not in self.sources)
        self._start_load(new, append=True, skip=loaded)

    def wait_for_loads(self, timeout_ms: int = 20000) -> bool:
        app = QtWidgets.QApplication.instance()
        deadline = QtCore.QDeadlineTimer(timeout_ms)
        while self.h5_load_worker is not None and not deadline.hasExpired():
            self.h5_load_worker.wait(20)
            if app is not None:
                app.processEvents()
        if app is not None:
            app.processEvents()
        return self.h5_load_worker is None

    def _loaded_h5_files(self) -> set[Path]:
        return {Path(curve.h5_path).resolve() for curve in self._base_curves if curve.h5_path}

    def _start_load(self, paths: list[Path], append: bool, skip: set[Path] | None = None) -> None:
        self._say(f"Reading {', '.join(path.name for path in paths)}…")
        self.open_button.setEnabled(False)
        worker = self.h5_load_worker = FilesLoadWorker(paths, self, skip=skip)
        worker.completed.connect(lambda result: self._load_complete(result, append))
        worker.failed.connect(lambda message: self._say(f"Could not read HDF5: {message}"))
        worker.finished.connect(self._load_finished)
        worker.start()

    def _load_finished(self) -> None:
        if self.h5_load_worker is not None:
            self.h5_load_worker.deleteLater()
        self.h5_load_worker = None
        self.open_button.setEnabled(True)

    def _load_complete(self, result: LoadResult, append: bool) -> None:
        selected = self._selected_curve_indices() if append else []
        curves = [curve for curve in result.curves if self._keep_curve(curve)]
        if not append:
            self._loaded_stamps = {}
        for h5 in {Path(curve.h5_path).resolve() for curve in result.curves if curve.h5_path}:
            self._loaded_stamps[h5] = _mtime_ns(h5)
        self._base_curves = (self._base_curves + curves) if append else curves
        self.curves = _with_file_labels(self._base_curves)
        self._refill_curve_list(select_first=not append)
        if append:
            self._select_curve_indices(selected)
        self._update_files_label()
        notes = []
        if result.analysis:
            notes.append(f"{len(curves)} curve(s) from {len(result.analysis)} HDF5 file(s)")
        if result.frames_1d:
            notes.append(f"{len(result.frames_1d)} frames_1d plan file(s) listed under Live")
            self.plan_files_opened.emit([str(path) for path in result.frames_1d])
        if result.processed_files:
            notes.append(f"{len(result.processed)} processed curve(s) listed under Processed")
            self.processed_opened.emit(list(result.processed))
        if result.raw:
            notes.append(f"{len(result.raw)} raw detector frame(s)")
            self.raw_files_found.emit([str(path) for path in result.raw])
        if result.unknown:
            names = "; ".join(f"{path.name}: {reason}" for path, reason in result.unknown[:3])
            more = f" and {len(result.unknown) - 3} more" if len(result.unknown) > 3 else ""
            notes.append(f"not shown: {names}{more}")
        self._say(("Opened " + ", ".join(notes) + ".") if notes else "No HDF5 files found there.")
        self.selection_changed.emit()

    def _update_files_label(self) -> None:
        self._view_cache.clear()  # the file set changed: labels may change
        files = self._loaded_h5_files()
        if not self.curves:
            self.files_label.setText("No HDF5 loaded")
            self.files_label.setToolTip("")
            return
        self.files_label.setText(f"{len(files)} HDF5 file(s), {len(self.curves)} curves")
        self.files_label.setToolTip("\n".join(sorted(str(path) for path in files)))

    def _keep_curve(self, curve: H5CurveRecord) -> bool:
        if _record_key(curve) in self._removed_curve_keys:
            return False
        return not (curve.h5_path and Path(curve.h5_path).resolve() in self._removed_files)

    # ---- removing -----------------------------------------------------------

    def remove_selected_curves(self) -> None:
        selected = self._selected_curve_indices()
        if not selected:
            self._say("Select the curves to remove from the list.")
            return
        keys = {_record_key(self.curves[index]) for index in selected}
        self._removed_curve_keys |= keys
        self._apply_removal(f"Removed {len(keys)} curve(s) from the list (Reload brings them back).")

    def remove_selected_files(self) -> None:
        selected = self._selected_curve_indices()
        files = {Path(self.curves[index].h5_path).resolve() for index in selected if self.curves[index].h5_path}
        if not files:
            self._say("Select a curve from each HDF5 file to remove.")
            return
        self._removed_files |= files
        self.sources = [source for source in self.sources if Path(source).resolve() not in files]
        names = ", ".join(sorted(path.name for path in files))
        self._apply_removal(f"Removed {len(files)} HDF5 file(s) from the list: {names}")

    def _apply_removal(self, message: str) -> None:
        if self.h5_load_worker is not None:
            self._say("An HDF5 file is still being read; remove curves when it has finished.")
            return
        self._base_curves = [curve for curve in self._base_curves if self._keep_curve(curve)]
        self.curves = _with_file_labels(self._base_curves)
        self.background_keys &= {_record_key(curve) for curve in self.curves}
        self._refill_curve_list()
        if not self._loaded_h5_files() and not self._removed_curve_keys:
            self.sources = []
        self._update_files_label()
        self._say(message)
        self.selection_changed.emit()

    # ---- context menu -------------------------------------------------------

    def _show_curve_list_menu(self, position: QtCore.QPoint) -> None:
        item = self.curve_list.itemAt(position)
        if item is not None and not item.isSelected():
            self.curve_list.clearSelection()
            item.setSelected(True)
        count = len(self._selected_curve_indices())
        menu = QtWidgets.QMenu(self.curve_list)
        curves_action = menu.addAction(f"Remove {count} selected curve(s) from list", self.remove_selected_curves)
        files_action = menu.addAction("Remove whole HDF5 file(s) of the selection", self.remove_selected_files)
        curves_action.setEnabled(count > 0)
        files_action.setEnabled(count > 0)
        record = self.context_record(item)
        metadata = menu.addAction("Show HDF5 metadata of this curve", lambda: self.request_metadata(record))
        metadata.setEnabled(record is not None and bool(record.h5_path))
        menu.addSeparator()
        menu.addAction("Expand all", self.curve_list.expandAll)
        menu.addAction("Collapse all", self.curve_list.collapseAll)
        menu.exec(self.curve_list.viewport().mapToGlobal(position))

    def context_record(self, item: QtWidgets.QTreeWidgetItem | None) -> H5CurveRecord | None:
        """The curve right-clicked on; for a heading, its first curve; else the first selected."""
        while item is not None:
            value = item.data(0, CURVE_INDEX_ROLE)
            if value is not None and 0 <= int(value) < len(self.curves):
                return self.curves[int(value)]
            item = item.child(0) if item.childCount() else None
        selected = self._selected_curve_indices()
        return self.curves[selected[0]] if selected else None

    def request_metadata(self, record: H5CurveRecord | None = None) -> None:
        record = record or self.context_record(None)
        if record is None or not record.h5_path:
            self._say("Select a curve from an HDF5 file to see its metadata.")
            return
        self.metadata_requested.emit(str(record.h5_path), record.group_path)

    # ---- tree ---------------------------------------------------------------

    def _curve_items(self) -> list[QtWidgets.QTreeWidgetItem]:
        items: list[QtWidgets.QTreeWidgetItem] = []

        def walk(item: QtWidgets.QTreeWidgetItem) -> None:
            if item.data(0, CURVE_INDEX_ROLE) is not None:
                items.append(item)
            for child in range(item.childCount()):
                walk(item.child(child))

        for top in range(self.curve_list.topLevelItemCount()):
            walk(self.curve_list.topLevelItem(top))
        return items

    def _node_items(self) -> list[QtWidgets.QTreeWidgetItem]:
        nodes: list[QtWidgets.QTreeWidgetItem] = []

        def walk(item: QtWidgets.QTreeWidgetItem) -> None:
            if item.data(0, CURVE_INDEX_ROLE) is None:
                nodes.append(item)
                for child in range(item.childCount()):
                    walk(item.child(child))

        for top in range(self.curve_list.topLevelItemCount()):
            walk(self.curve_list.topLevelItem(top))
        return nodes

    def _selected_curve_indices(self) -> list[int]:
        """Selected curves in display order; a selected group heading stands for all its curves."""
        indices: list[int] = []
        seen: set[int] = set()

        def walk(item: QtWidgets.QTreeWidgetItem, inherited: bool) -> None:
            selected = inherited or item.isSelected()
            value = item.data(0, CURVE_INDEX_ROLE)
            if value is not None and selected and int(value) not in seen:
                seen.add(int(value))
                indices.append(int(value))
            for child in range(item.childCount()):
                walk(item.child(child), selected)

        for top in range(self.curve_list.topLevelItemCount()):
            walk(self.curve_list.topLevelItem(top), False)
        return indices

    def _select_curve_indices(self, indices: list[int]) -> None:
        wanted = set(indices)
        for item in self._curve_items():
            if item.data(0, CURVE_INDEX_ROLE) in wanted:
                item.setSelected(True)

    def clear_selection(self) -> None:
        self.curve_list.clearSelection()
        self.raw_tree.clearSelection()

    def select_records(self, records: list[H5CurveRecord]) -> None:
        keys = {_record_key(record) for record in records}
        self.curve_list.clearSelection()
        self._select_curve_indices([index for index, curve in enumerate(self.curves) if _record_key(curve) in keys])

    def _refill_curve_list(self, select_first: bool = False) -> None:
        """Rebuild the tree: final results, references, processing steps, original data."""
        needle = self.filter_edit.text().strip().lower()
        source = self.source_combo.currentData() or "all"
        expanded = {} if select_first else {
            node.data(0, NODE_PATH_ROLE): node.isExpanded() for node in self._node_items()
        }
        blocker = QtCore.QSignalBlocker(self.curve_list)
        self.curve_list.clear()
        base = self._base_curves if len(self._base_curves) == len(self.curves) else self.curves
        final_files = {curve.h5_path or "" for curve in base if _is_final_record(curve)}
        placed = []
        for index, curve in enumerate(self.curves):
            if not _curve_matches_source(curve, source):
                continue
            category, nodes, leaf = curve_tree_place(base[index], final_files)
            if needle:
                text = " ".join([curve.label, curve.group_path, leaf] + [title for _key, title in nodes]).lower()
                if needle not in text:
                    continue
            placed.append((index, curve, category, nodes, leaf))
        files_in: dict[str, set[str]] = {}
        for _index, curve, category, _nodes, _leaf in placed:
            files_in.setdefault(category, set()).add(curve.h5_path or "")
        prefixes = _file_prefixes([curve.h5_path for curve in self.curves if curve.h5_path])
        bold = QtGui.QFont(self.curve_list.font())
        bold.setBold(True)
        for category, title, _open in CURVE_CATEGORIES:
            rows = [row for row in placed if row[2] == category]
            if not rows:
                continue
            top = _tree_node(title, (category,))
            top.setFont(0, bold)
            self.curve_list.addTopLevelItem(top)
            made: dict[tuple[str, ...], QtWidgets.QTreeWidgetItem] = {}
            for index, curve, _category, nodes, leaf in rows:
                if len(files_in[category]) > 1:
                    h5 = curve.h5_path or ""
                    nodes = [(f"file:{h5}", prefixes.get(h5, Path(h5).stem or "file"))] + nodes
                parent, path = top, (category,)
                for key, node_title in nodes:
                    path = path + (key,)
                    node = made.get(path)
                    if node is None:
                        node = made[path] = _tree_node(node_title, path)
                        parent.addChild(node)
                    parent = node
                item = QtWidgets.QTreeWidgetItem()
                item.setData(0, CURVE_INDEX_ROLE, index)
                item.setData(0, ITEM_TEXT_ROLE, leaf)
                self._style_item(item, curve)
                parent.addChild(item)
            _fold_single_curve_nodes(top)
            _label_node_counts(top)
        for node in self._node_items():
            path = node.data(0, NODE_PATH_ROLE)
            if needle:
                node.setExpanded(True)
            elif path in expanded:
                node.setExpanded(expanded[path])
            else:
                category = str(path).split(NODE_PATH_SEPARATOR, 1)[0]
                node.setExpanded(next((opened for key, _t, opened in CURVE_CATEGORIES if key == category), False))
        if select_first:
            items = self._curve_items()
            if items:
                items[0].setSelected(True)
                self.curve_list.scrollToItem(items[0])
        del blocker

    def _style_item(self, item: QtWidgets.QTreeWidgetItem, curve: H5CurveRecord) -> None:
        label = item.data(0, ITEM_TEXT_ROLE) or curve.label
        item.setBackground(0, QtGui.QBrush())
        item.setToolTip(0, curve.label)
        if _record_key(curve) in self.background_keys:
            label = f"[BG] {label}"
            item.setBackground(0, QtGui.QColor("#fff2a8"))
            item.setToolTip(0, f"Background curve\n{curve.label}")
        item.setText(0, label)

    def set_background_records(self, records: list[H5CurveRecord]) -> None:
        """Mark these curves as the background ([BG]) in the tree."""
        self.background_keys = {_record_key(record) for record in records}
        for item in self._curve_items():
            self._style_item(item, self.curves[int(item.data(0, CURVE_INDEX_ROLE))])

    # ---- curves -------------------------------------------------------------

    def selected_records(self) -> list[H5CurveRecord]:
        return [self.curves[index] for index in self._selected_curve_indices()]

    def plot_label(self, record: H5CurveRecord) -> str:
        """Legend text: the names shown in the tree, "Au · 11.9000 keV  (#001)".

        The file name goes in front when the curve's tree section holds curves of several files,
        the same rule the tree uses for its file nodes.
        """
        base = self._base_curves if len(self._base_curves) == len(self.curves) else self.curves
        index = next((i for i, curve in enumerate(self.curves) if curve is record), None)
        source = base[index] if index is not None else record
        final_files = {curve.h5_path or "" for curve in base if _is_final_record(curve)}
        category, nodes, leaf = curve_tree_place(source, final_files)
        label = " · ".join([title for _key, title in nodes] + [leaf])
        files = {curve.h5_path or "" for curve in base if curve_tree_place(curve, final_files)[0] == category}
        if len(files) > 1 and record.h5_path:
            prefix = _file_prefixes([curve.h5_path for curve in self.curves if curve.h5_path]).get(record.h5_path, "")
            label = f"{Path(prefix).name} | {label}" if prefix else label
        return label

    def curve_for_record(self, record: H5CurveRecord) -> ViewCurve:
        """The record as a ViewCurve; read once and reused (live redraws) until the file changes."""
        h5_path = Path(record.h5_path or "")
        key = _record_key(record)
        stamp = h5_path.stat().st_mtime_ns
        cached = self._view_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        curve = self._read_view_curve(record, h5_path)
        self._view_cache[key] = (stamp, curve)
        while len(self._view_cache) > VIEW_CACHE_LIMIT:
            self._view_cache.pop(next(iter(self._view_cache)))
        return curve

    def _read_view_curve(self, record: H5CurveRecord, h5_path: Path) -> ViewCurve:
        q, intensity, sigma = _read_curve_from_h5_path(h5_path, record)
        scale = None
        cf = thickness = xrf_bkg = None
        with h5py.File(h5_path, "r") as handle:
            factors = curve_cf_thickness(handle, record)
            if factors is not None:
                group = handle.get(record.group_path)
                header = xanos_curve_header_info(handle, group, record.row)[1] if isinstance(group, h5py.Group) else {}
                xrf_bkg = header.get("xrf_bkg")
        if factors is not None:
            scale = factors[0] / factors[1]
            cf, thickness = factors
        return ViewCurve(
            label=self.plot_label(record),
            q=q,
            intensity=intensity,
            sigma=sigma,
            kind=curve_kind(record),
            level=LEVEL_ANALYSIS,
            energy_kev=record.energy_kev,
            origin="files",
            source_path=str(h5_path),
            absolute_scale=scale,
            record=record,
            cf=cf,
            thickness=thickness,
            xrf_bkg=None if xrf_bkg is None else float(xrf_bkg),
        )

    def selected_curves(self, limit: int | None = None) -> list[ViewCurve]:
        """Selected curves that can be read; the others are named in :attr:`read_note`
        (a file locked by a running Dashboard task must not stop the live plot)."""
        records = self.selected_records()
        if limit is not None:
            records = records[:limit]
        curves: list[ViewCurve] = []
        failed: dict[str, str] = {}
        for record in records:
            try:
                curves.append(self.curve_for_record(record))
            except (OSError, KeyError, ValueError) as exc:
                failed.setdefault(Path(record.h5_path or "").name, str(exc))
        self.read_note = (
            " Could not read " + "; ".join(f"{name}: {error}" for name, error in failed.items()) + "."
            if failed else ""
        )
        return curves
