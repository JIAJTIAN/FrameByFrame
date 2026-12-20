"""Read-only HDF5 curve discovery, export helpers and the HDF5 metadata panel used by the FrameByFrame Viewer."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.viewer.curves import interpolate_to_q, subtract_background_curve

from aswaxs_live.reduction.xanos_export import write_xanos_curve_file, xanos_curve_header_info


H5_FILTER = "HDF5 files (*.h5 *.hdf5);;All files (*)"
IQ_X_LABEL = r"$q$ ($\mathrm{\AA}^{-1}$)"
IQ_Y_LABEL = r"$I(q)$ (a.u.)"
IQ_ABSOLUTE_Y_LABEL = r"$I(q)\times CF/t$ (cm$^{-1}$)"
PUBLICATION_COLORS = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]
SOURCE_FILTERS = [
    ("All data", "all"),
    ("SAXS / Pil300K", "saxs"),
    ("WAXS / Eig1M", "waxs"),
    ("Combined / stitched", "combined"),
]
MAX_CURVE_ROWS_PER_GROUP = 250
MAX_TREE_ITEMS = 6000
MAX_ERROR_BAR_POINTS = 450
MIN_Q_GRID_POINTS = 8
Q_DATASET_NAMES = {"q", "Q", "q_A^-1", "q_invA", "q_nm^-1"}
METADATA_GROUP_NAMES = {
    "task",
    "metadata",
    "parameters",
    "normalization_factors",
    "subtraction_map",
    "detector_summary",
    "monitor_summary",
    "sample_summary",
    "scan_summary",
    "data_reference_summary",
}


@dataclass(frozen=True)
class H5CurveRecord:
    label: str
    h5_path: str | None
    group_path: str
    q_path: str
    i_path: str
    y_name: str
    sigma_path: str | None
    row: int | None
    group_index: int | None = None  # measurement group of this row, when the HDF5 says
    energy_kev: float | None = None
    group_role: str = ""  # e.g. "GC", "empty", "solvent", the ASAXS output name


# Left-list sections: (key, title, open by default). Final data first.
CURVE_CATEGORIES = (
    ("final", "Final results", True),
    ("references", "References (solvent, empty, air)", False),
    ("steps", "Processing steps", False),
    ("original", "Original data (group averages)", False),
    ("other", "Other curves", False),
)
REFERENCE_TITLES = {"solvent": "solvent", "empty": "empty", "air": "air"}
CURVE_INDEX_ROLE = QtCore.Qt.ItemDataRole.UserRole
NODE_PATH_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1
ITEM_TEXT_ROLE = QtCore.Qt.ItemDataRole.UserRole + 2


class H5MetadataPanel(QtWidgets.QWidget):
    """Read-only HDF5 structure and metadata browser: the I-q viewer's "HDF5 Metadata" tab.

    Right-click a curve in the I-q list and choose "Show HDF5 metadata" to open its file
    here with the curve's group selected.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.current_path: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        file_row = QtWidgets.QHBoxLayout()
        self.file_label = QtWidgets.QLabel("No file. Right-click a curve and choose Show HDF5 metadata, or open a file.")
        self.file_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.file_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        open_button = QtWidgets.QPushButton("Open HDF5...")
        open_button.clicked.connect(self.browse_file)
        reload_button = QtWidgets.QPushButton("Reload")
        reload_button.clicked.connect(lambda: self.load(self.current_path) if self.current_path else None)
        file_row.addWidget(self.file_label, 1)
        file_row.addWidget(open_button)
        file_row.addWidget(reload_button)
        root.addLayout(file_row)

        search_row = QtWidgets.QHBoxLayout()
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Search structure/metadata")
        self.search_edit.textChanged.connect(self._apply_tree_filter)
        search_row.addWidget(QtWidgets.QLabel("Search"))
        search_row.addWidget(self.search_edit, 1)
        root.addLayout(search_row)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(["Name", "Kind", "Shape", "Dtype", "Preview / attrs"])
        self.tree.header().setStretchLastSection(True)
        for column, width in enumerate((300, 70, 90, 80)):
            self.tree.setColumnWidth(column, width)
        self.tree.itemExpanded.connect(lambda _item: self._fit_name_column())
        self.tree.itemSelectionChanged.connect(self._show_selected_details)
        splitter.addWidget(self.tree)

        self.detail_tabs = QtWidgets.QTabWidget()
        self.details_text = QtWidgets.QPlainTextEdit()
        self.details_text.setReadOnly(True)
        self.metadata_text = QtWidgets.QPlainTextEdit()
        self.metadata_text.setReadOnly(True)
        self.detail_tabs.addTab(self.details_text, "Selected Item")
        self.detail_tabs.addTab(self.metadata_text, "Metadata Summary")
        splitter.addWidget(self.detail_tabs)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setObjectName("ToolStatus")
        root.addWidget(self.status_label)

    def browse_file(self) -> None:
        start = self.current_path.parent if self.current_path else Path.home()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open HDF5 metadata", str(start), H5_FILTER)
        if path:
            self.load(path)

    def load(self, path: Path | str, select: str | None = None) -> None:
        """Show ``path`` (read-only); ``select`` is an HDF5 path to select and reveal, e.g. a curve's group."""
        path = Path(path)
        if self.current_path != path or self.tree.topLevelItemCount() == 0:
            self._load_tree(path)
        if select:
            self.select_path(select)

    def _load_tree(self, path: Path) -> None:
        self.current_path = path
        self.file_label.setText(str(path))
        self.tree.clear()
        self.details_text.clear()
        self.metadata_text.clear()
        if not path.exists():
            self.status_label.setText("HDF5 file does not exist.")
            return
        counter = {"items": 0, "truncated": False}
        try:
            with h5py.File(path, "r") as handle:
                root = QtWidgets.QTreeWidgetItem(["/", "file", "", "", _attrs_preview(handle)])
                root.setData(0, QtCore.Qt.ItemDataRole.UserRole, "/")
                self.tree.addTopLevelItem(root)
                add_h5_children(root, handle, counter)
                root.setExpanded(True)
                self.metadata_text.setPlainText(metadata_summary(handle))
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Could not read HDF5: {exc}")
            return
        suffix = " Tree truncated for speed." if counter["truncated"] else ""
        self.status_label.setText(f"Loaded {counter['items']} HDF5 items.{suffix}")
        self._apply_tree_filter()

    def select_path(self, h5_path: str) -> bool:
        """Select the tree item of ``h5_path`` (or its nearest listed parent) and reveal it."""
        target = "/" + h5_path.strip("/")
        found: QtWidgets.QTreeWidgetItem | None = None
        best = -1
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value() is not None:
            item = iterator.value()
            value = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole) or "")
            if value == target or (value != "/" and target.startswith(value + "/")) or value == "/":
                if len(value) > best:
                    found, best = item, len(value)
            iterator += 1
        if found is None:
            return False
        self.search_edit.clear()
        parent = found.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        found.setExpanded(True)
        self._fit_name_column()
        self.tree.setCurrentItem(found)
        self.tree.scrollToItem(found, QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter)
        self.detail_tabs.setCurrentWidget(self.details_text)
        return str(found.data(0, QtCore.Qt.ItemDataRole.UserRole)) == target

    def _fit_name_column(self) -> None:
        """Names in full (nested groups are deep), within reason."""
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(0, max(300, min(self.tree.columnWidth(0) + 12, 520)))

    def _show_selected_details(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            self.details_text.clear()
            return
        item = items[0]
        path = item.data(0, QtCore.Qt.ItemDataRole.UserRole) or item.text(0)
        lines = [
            f"Path: {path}",
            f"Kind: {item.text(1)}",
            f"Shape: {item.text(2)}",
            f"Dtype: {item.text(3)}",
            "",
            item.text(4),
        ]
        if item.text(1) in {"group", "file"} and self.current_path is not None:
            lines.extend(["", *self._group_contents(str(path))])
        self.details_text.setPlainText("\n".join(line for line in lines if line is not None))

    def _group_contents(self, h5_path: str) -> list[str]:
        """A group's datasets with their values (short ones) and its attributes."""
        try:
            with h5py.File(self.current_path, "r") as handle:
                group = handle[h5_path]
                if not isinstance(group, h5py.Group):
                    return []
                lines = _metadata_group_lines(group)
        except Exception as exc:  # noqa: BLE001 - show the problem in the panel
            return [f"Could not read {h5_path}: {exc}"]
        return ["Contents:", *lines] if lines else []

    def _apply_tree_filter(self) -> None:
        needle = self.search_edit.text().strip().lower()

        def apply(item: QtWidgets.QTreeWidgetItem) -> bool:
            text = " ".join(item.text(column) for column in range(item.columnCount())).lower()
            child_match = False
            for child_index in range(item.childCount()):
                child_match = apply(item.child(child_index)) or child_match
            matched = not needle or needle in text or child_match
            item.setHidden(not matched)
            if needle and child_match:
                item.setExpanded(True)
            return matched

        for index in range(self.tree.topLevelItemCount()):
            apply(self.tree.topLevelItem(index))


def discover_iq_curves(handle: h5py.File, source_path: Path | None = None, source_label: str = "") -> list[H5CurveRecord]:
    records: list[H5CurveRecord] = []
    roles = group_roles(handle)

    def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
        if not isinstance(obj, h5py.Group):
            return
        q_obj = _q_dataset_for_group(obj)
        if q_obj is None:
            return
        if q_obj.ndim == 0 or q_obj.ndim > 2:
            return
        candidates = _curve_y_datasets(obj, q_obj)
        energy = obj.get("energy")
        for y_name, i_obj in candidates:
            rows = _curve_row_count(q_obj, i_obj)
            rows = min(rows, MAX_CURVE_ROWS_PER_GROUP)
            sigma_path = _matching_sigma_path(obj, y_name, i_obj.shape)
            for row in range(rows):
                row_index = row if _dataset_has_curve_rows(i_obj) else None
                label = _curve_label(obj, y_name, row_index, energy)
                if source_label:
                    label = f"{source_label} | {label}"
                group_index = _row_number(obj, "group_index", row_index)
                records.append(
                    H5CurveRecord(
                        label=label,
                        h5_path=str(source_path) if source_path is not None else None,
                        group_path=obj.name,
                        q_path=q_obj.name,
                        i_path=i_obj.name,
                        y_name=y_name,
                        sigma_path=sigma_path,
                        row=row_index,
                        group_index=group_index,
                        energy_kev=_row_energy(obj, energy, row_index),
                        group_role=roles.get(group_index, "") if group_index is not None else "",
                    )
                )

    handle.visititems(visitor)
    return sorted(records, key=lambda record: (_stage_sort_key(record.group_path, record.y_name), record.label))


def read_curve_row(handle: h5py.File, record: H5CurveRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    q_dataset = handle[record.q_path]
    intensity_dataset = handle[record.i_path]
    sigma_dataset = handle[record.sigma_path] if record.sigma_path else None
    if record.row is None:
        q = np.asarray(q_dataset[()], dtype=float)
        intensity = np.asarray(intensity_dataset[()], dtype=float)
        sigma = np.asarray(sigma_dataset[()], dtype=float) if sigma_dataset is not None else None
        return q, intensity, sigma
    row = int(record.row)
    intensity = np.asarray(intensity_dataset[row] if intensity_dataset.ndim > 1 else intensity_dataset[()], dtype=float)
    if sigma_dataset is None:
        sigma = None
    else:
        sigma = np.asarray(sigma_dataset[row] if sigma_dataset.ndim > 1 else sigma_dataset[()], dtype=float)
    q_row = row if q_dataset.ndim > 1 and row < q_dataset.shape[0] else 0
    q = np.asarray(q_dataset[q_row] if q_dataset.ndim > 1 else q_dataset[()], dtype=float)
    return q, intensity, sigma


def _row_number(group: h5py.Group, name: str, row: int | None) -> int | None:
    """An integer per curve row (dataset) or per curve (attribute), e.g. group_index."""
    value: object = None
    child = group.get(name)
    try:
        if isinstance(child, h5py.Dataset):
            values = np.asarray(child[()]).reshape(-1)
            if values.size:
                value = values[row] if row is not None and row < values.size else (values[0] if values.size == 1 else None)
        elif name in group.attrs:
            value = np.asarray(group.attrs[name]).reshape(-1)[0]
        return None if value is None else int(value)
    except (TypeError, ValueError, IndexError):
        return None


def _row_energy(group: h5py.Group, energy: object, row: int | None) -> float | None:
    value: object = None
    try:
        if isinstance(energy, h5py.Dataset) and energy.ndim <= 1 and energy.size:
            values = np.asarray(energy[()], dtype=float).reshape(-1)
            value = values[row] if row is not None and row < values.size else (values[0] if values.size == 1 else None)
        elif "energy_kev" in group.attrs:
            value = float(np.asarray(group.attrs["energy_kev"]).reshape(-1)[0])
        value = None if value is None else float(value)
    except (TypeError, ValueError, IndexError):
        return None
    return value if value is not None and np.isfinite(value) else None


def group_roles(handle: h5py.File) -> dict[int, str]:
    """What each measurement group is, from the task (GC, air, empty, ASAXS samples and solvents).

    SAXS only has no GC, air or empty group: files written before 6.10.0 still list the
    hidden defaults (1, 2, 3), so they are ignored there, and the group sample names
    (stored since 6.10.0) are used instead.
    """
    roles: dict[int, list[str]] = {}

    def add(raw: object, name: str) -> None:
        try:
            group = int(np.asarray(raw).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            return
        if group > 0 and name and name not in roles.setdefault(group, []):
            roles[group].append(name)

    mode = handle.get("/entry/task/reduction_mode")
    saxs_only = isinstance(mode, h5py.Dataset) and _value_preview(mode[()]).strip().lower() == "saxs"
    task_roles = handle.get("/entry/task/sample_roles")
    if isinstance(task_roles, h5py.Group) and saxs_only:
        names = task_roles.get("saxs_group_names")
        if isinstance(names, h5py.Dataset) and names.ndim == 1 and names.dtype.kind in {"S", "O", "U"}:
            for index, name in enumerate(names[()], start=1):
                add(index, _value_preview(name).strip())
    elif isinstance(task_roles, h5py.Group):
        for key, name in (("gc_group", "GC"), ("air_group", "air"), ("empty_group", "empty")):
            if isinstance(task_roles.get(key), h5py.Dataset):
                add(task_roles[key][()], name)
        pairs = task_roles.get("asaxs_pairs")
        for item in pairs.values() if isinstance(pairs, h5py.Group) else ():
            if not isinstance(item, h5py.Group):
                continue
            if isinstance(item.get("sample_group"), h5py.Dataset):
                name = _value_preview(item["output_name"][()]) if isinstance(item.get("output_name"), h5py.Dataset) else "sample"
                add(item["sample_group"][()], name)
            if isinstance(item.get("solvent_group"), h5py.Dataset):
                add(item["solvent_group"][()], "solvent")
    outputs = None if saxs_only else handle.get("/entry/asaxs_outputs")
    for output in outputs.values() if isinstance(outputs, h5py.Group) else ():
        metadata = output.get("metadata") if isinstance(output, h5py.Group) else None
        if not isinstance(metadata, h5py.Group):
            continue
        for key, name in (
            ("gc_group", "GC"),
            ("air_group", "air"),
            ("empty_group", "empty"),
            ("sample_group", str(output.attrs.get("output_name", output.name.rsplit("/", 1)[-1]))),
            ("solvent_group", "solvent"),
        ):
            if isinstance(metadata.get(key), h5py.Dataset):
                add(metadata[key][()], name)
    return {group: " / ".join(names) for group, names in roles.items()}


NODE_PATH_SEPARATOR = "\x1f"


def _is_final_record(record: H5CurveRecord) -> bool:
    path = record.group_path
    return path.startswith("/entry/asaxs_outputs/") and "/references/" not in path or path.startswith("/entry/final/")


def curve_tree_place(record: H5CurveRecord, final_files: set[str]) -> tuple[str, list[tuple[str, str]], str]:
    """Where a curve goes in the left tree: (section, [(node key, node title), ...], row text).

    Final results come first: the ASAXS outputs (or, for a SAXS-only task whose file has
    none, the stitched group averages). References, processing steps and the original
    group averages follow in their own sections.
    """
    parts = record.group_path.strip("/").split("/")
    y_name = record.y_name
    leaf = _tree_leaf_text(record)
    group_node = [(f"group:{record.group_index}", _group_title(record))] if record.group_index is not None else []
    if parts[:2] == ["entry", "asaxs_outputs"] and len(parts) >= 3:
        name = parts[2]
        if len(parts) >= 5 and parts[3] == "references":
            reference = parts[4]
            return "references", [(f"output:{name}", name), (f"reference:{reference}", REFERENCE_TITLES.get(reference, reference))], leaf
        extra = [] if y_name == "I" else [(f"y:{y_name}", y_name)]
        return "final", [(f"output:{name}", name)] + extra, leaf
    if parts[:2] == ["entry", "final"]:
        return "final", [("legacy", "Legacy final")], leaf
    if "process_03_glassy_carbon_normalization" in parts:
        return "steps", [(f"gc:{y_name}", f"GC normalized · {_short_y_name(y_name)}")], leaf
    if "process_02_background_subtraction" in parts:
        return "steps", [(f"bg:{y_name}", f"Background corrected · {_short_y_name(y_name)}")], leaf
    if "stitched_averages" in parts:
        if (record.h5_path or "") in final_files:
            return "original", [("stitched", "Stitched group averages")] + group_node, leaf
        return "final", group_node or [("stitched", "Stitched curves")], leaf
    if "process_01_reduction" in parts:
        title = "Detector group averages" + ("" if y_name == "I" else f" · {y_name}")
        return "original", [(f"detector:{y_name}", title)] + group_node, leaf
    return "other", [(f"other:{record.group_path}:{y_name}", f"{_friendly_group_label(record.group_path)} · {y_name}")], leaf


def _group_title(record: H5CurveRecord) -> str:
    title = f"Group {record.group_index}"
    return f"{title} · {record.group_role}" if record.group_role else title


def _short_y_name(y_name: str) -> str:
    text = y_name[2:] if y_name.startswith("I_") else y_name
    for suffix in ("_normalized", "_corrected"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return {"gc": "GC"}.get(text, text)


def _tree_leaf_text(record: H5CurveRecord) -> str:
    energy = f"{record.energy_kev:.4f} keV" if record.energy_kev is not None else ""
    if record.row is not None:
        number = f"#{record.row + 1:03d}"
        return f"{energy}  ({number})" if energy else number
    return energy or record.group_path.rsplit("/", 1)[-1]


def _tree_node(title: str, path: tuple[str, ...]) -> QtWidgets.QTreeWidgetItem:
    node = QtWidgets.QTreeWidgetItem([title])
    node.setData(0, NODE_PATH_ROLE, NODE_PATH_SEPARATOR.join(path))
    node.setData(0, ITEM_TEXT_ROLE, title)
    return node


def _fold_single_curve_nodes(item: QtWidgets.QTreeWidgetItem) -> None:
    """A heading holding just one curve is replaced by that curve ("Group 3 · empty · 8.9440 keV")."""
    for row in reversed(range(item.childCount())):
        child = item.child(row)
        if child.data(0, CURVE_INDEX_ROLE) is not None:
            continue
        _fold_single_curve_nodes(child)
        if child.childCount() == 1 and child.child(0).data(0, CURVE_INDEX_ROLE) is not None:
            leaf = child.takeChild(0)
            text = f"{child.data(0, ITEM_TEXT_ROLE)} · {leaf.data(0, ITEM_TEXT_ROLE)}"
            leaf.setData(0, ITEM_TEXT_ROLE, text)
            leaf.setText(0, text)  # the [BG] mark is put back by _refresh_curve_list_marks
            item.takeChild(row)
            item.insertChild(row, leaf)


def _label_node_counts(item: QtWidgets.QTreeWidgetItem) -> int:
    count = 0
    for row in range(item.childCount()):
        child = item.child(row)
        count += 1 if child.data(0, CURVE_INDEX_ROLE) is not None else _label_node_counts(child)
    item.setText(0, f"{item.data(0, ITEM_TEXT_ROLE)}  ({count})")
    return count


_SAMPLE_PROCESS_GROUPS = (
    "/entry/process_02_background_subtraction/data",
    "/entry/process_03_glassy_carbon_normalization/data",
)
_NORMALIZATION_FACTORS = "/entry/process_03_glassy_carbon_normalization/normalization_factors"


def curve_cf_thickness(handle: h5py.File, record: H5CurveRecord) -> tuple[float, float] | None:
    """The XAnoS CF and sample thickness of one curve row, or None when the HDF5 has none for it.

    Only curves the CF belongs to: the ``I`` of a group that stores its own per-energy
    ``xanos_calibration_factor`` (final ASAXS outputs and their references), and the sample
    curves of the background-subtraction / GC-normalization stages. Never a default of 1.
    """
    group = handle.get(record.group_path)
    if not isinstance(group, h5py.Group):
        return None
    row = int(record.row or 0)
    cf = thickness = np.nan
    if record.y_name == "I" and "xanos_calibration_factor" in group:
        return group_row_cf_thickness(group, row)
    elif record.group_path in _SAMPLE_PROCESS_GROUPS and record.y_name.startswith("I_sample"):
        factors = handle.get(_NORMALIZATION_FACTORS)
        if isinstance(factors, h5py.Group) and "xanos_calibration_factor" in factors and "sample_thickness" in factors:
            cf = _row_value(factors["xanos_calibration_factor"], row)
            thickness = _row_value(factors["sample_thickness"], row)
    if np.isfinite(cf) and cf > 0 and np.isfinite(thickness) and thickness > 0:
        return float(cf), float(thickness)
    return None


def group_row_cf_thickness(group: h5py.Group | None, row: int) -> tuple[float, float] | None:
    """CF and thickness of one row of a group that stores ``xanos_calibration_factor`` per row
    (an ASAXS ``corrected_I_q_E`` or reference curve), or None when it has no usable CF."""
    if not isinstance(group, h5py.Group) or "xanos_calibration_factor" not in group:
        return None
    cf = _row_value(group["xanos_calibration_factor"], row)
    thickness = np.nan
    if "sample_thickness" in group:
        thickness = _row_value(group["sample_thickness"], row)
    else:
        metadata = group.parent.get("metadata")
        if isinstance(metadata, h5py.Group) and "sample_thickness" in metadata:
            thickness = _row_value(metadata["sample_thickness"], 0)
    if np.isfinite(cf) and cf > 0 and np.isfinite(thickness) and thickness > 0:
        return float(cf), float(thickness)
    return None


def _row_value(dataset: h5py.Dataset, row: int) -> float:
    try:
        values = np.asarray(dataset[()], dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.nan
    if values.size == 0:
        return np.nan
    return float(values[row]) if row < values.size else (float(values[0]) if values.size == 1 else np.nan)


def _read_curve_from_h5_path(h5_path: Path, record: H5CurveRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with h5py.File(h5_path, "r") as handle:
        q, intensity, sigma = read_curve_row(handle, record)
    q = np.asarray(q, dtype=float).reshape(-1)
    intensity = np.asarray(intensity, dtype=float).reshape(-1)
    n = min(q.size, intensity.size)
    q = q[:n]
    intensity = intensity[:n]
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float).reshape(-1)[:n]
    return q, intensity, sigma


def _file_prefixes(paths: list[str]) -> dict[str, str]:
    """Each file's path relative to the folder all of them share, without .h5."""
    files = sorted(set(paths))
    if not files:
        return {}
    try:
        common = os.path.commonpath([str(Path(path).parent) for path in files])
    except ValueError:  # different drives
        common = ""
    prefixes: dict[str, str] = {}
    for path in files:
        prefix = _source_label(Path(common), Path(path)) if common else Path(path).stem
        prefixes[path] = prefix[: -len(".hdf5")] if prefix.endswith(".hdf5") else prefix
    return prefixes


def _with_file_labels(records: list[H5CurveRecord]) -> list[H5CurveRecord]:
    """Prefix each label with its file when curves come from more than one HDF5 file.

    The prefix is the file path relative to the folder all loaded files share
    (without .h5), e.g. ``Pil300K/sample_Pil300K_analysis | ...``.
    """
    files = sorted({record.h5_path for record in records if record.h5_path})
    if len(files) <= 1:
        return list(records)
    try:
        common = os.path.commonpath([str(Path(path).parent) for path in files])
    except ValueError:  # different drives
        common = ""
    labelled: list[H5CurveRecord] = []
    for record in records:
        if not record.h5_path:
            labelled.append(record)
            continue
        prefix = _source_label(Path(common), Path(record.h5_path)) if common else Path(record.h5_path).stem
        if prefix.endswith(".hdf5"):
            prefix = prefix[: -len(".hdf5")]
        labelled.append(replace(record, label=f"{prefix} | {record.label}"))
    return labelled


def _record_key(record: H5CurveRecord) -> tuple[str, str, int | None]:
    return (record.h5_path or "", record.i_path, record.row)


_SAXS_TOKEN = re.compile(r"(?<![a-z])(?:pil300k|saxs)(?![a-z])")
_WAXS_TOKEN = re.compile(r"(?<![a-z])(?:eig1m|eiger|waxs)(?![a-z])")


def _curve_matches_source(record: H5CurveRecord, source: str) -> bool:
    if source == "all":
        return True
    text = " ".join(
        value.lower()
        for value in (
            record.label,
            record.group_path,
            record.q_path,
            record.i_path,
            record.h5_path or "",
        )
    )
    if source in ("saxs", "waxs"):
        # Whole words only ("saxs" sits inside "asaxs", "waxs" inside "aswaxs"), and the file's own
        # name rather than its folders: Y:/ASWAXS/<user>_ASAXS/... says nothing about the detector.
        detector_text = " ".join(
            value.lower()
            for value in (record.label, record.group_path, record.q_path, record.i_path, Path(record.h5_path or "").name)
        )
        pattern = _SAXS_TOKEN if source == "saxs" else _WAXS_TOKEN
        return bool(pattern.search(detector_text)) and not _curve_matches_source(record, "combined")
    if source == "combined":
        return any(token in text for token in ("stitched", "combined", "asaxs_outputs", "/final/", "final /", "legacy final"))
    return True


class _HiddenPoints:
    """Points a log I axis cannot draw after a background subtraction (I <= 0), for the status line."""

    def __init__(self) -> None:
        self.count = 0
        self.q_min = np.inf
        self.q_max = -np.inf

    def add(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=float)
        q = q[np.isfinite(q)]
        if q.size:
            self.count += int(q.size)
            self.q_min = min(self.q_min, float(q.min()))
            self.q_max = max(self.q_max, float(q.max()))

    def note(self) -> str:
        if not self.count:
            return ""
        return (
            f" {self.count} point(s) <= 0 after subtraction at q {self.q_min:.3g}-{self.q_max:.3g} cannot be drawn on"
            " log I; negative ones are shown as hollow markers at |I|. Background larger than the sample there:"
            " check the factor and the background curve."
        )


def _background_already_subtracted(record: H5CurveRecord) -> bool:
    """Final results and the background/GC processing steps already have their background removed."""
    path = record.group_path
    return _is_final_record(record) or any(
        step in path for step in ("/process_02_background_subtraction/", "/process_03_glassy_carbon_normalization/")
    )


def _subtracted_twice_note(labels: list[str]) -> str:
    if not labels:
        return ""
    names = ", ".join(labels[:2]) + (f" and {len(labels) - 2} more" if len(labels) > 2 else "")
    return (
        f" Note: {names} already has its background subtracted (final result or processing step);"
        " subtracting a background again removes it twice. Use the group averages under"
        " 'Original data' or 'References' as sample and background."
    )


def _plot_mask(q: np.ndarray, intensity: np.ndarray, log_q: bool, log_i: bool) -> np.ndarray:
    mask = np.isfinite(q) & np.isfinite(intensity)
    if log_q:
        mask &= q > 0
    if log_i:
        mask &= intensity > 0
    return mask


def _apply_iq_axes_style(ax: Any) -> None:
    ax.set_xlabel(IQ_X_LABEL)
    ax.set_ylabel(IQ_Y_LABEL)
    ax.grid(True, which="major", color="#d0d0d0", linewidth=0.7, alpha=0.75)
    ax.grid(True, which="minor", color="#e8e8e8", linewidth=0.45, alpha=0.55)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    try:
        ax.set_box_aspect(1)
    except AttributeError:
        pass


def _publication_color(index: int, total: int) -> str:
    if total <= len(PUBLICATION_COLORS):
        return PUBLICATION_COLORS[index % len(PUBLICATION_COLORS)]
    try:
        from matplotlib import colormaps

        return colormaps["viridis"](index / max(1, total - 1))
    except Exception:  # noqa: BLE001 - color fallback should never break plotting.
        return PUBLICATION_COLORS[index % len(PUBLICATION_COLORS)]


def _safe_filename(label: str, max_length: int = 120) -> str:
    text = re.sub(r"[^\w.\-]+", "_", label.strip(), flags=re.ASCII).strip("._")
    return (text or "curve")[:max_length]


def _write_curve_export(
    path: Path,
    q: np.ndarray,
    intensity: np.ndarray,
    sigma: np.ndarray | None,
    *,
    label: str,
    record: H5CurveRecord,
    background_label: str | None,
    background_factor: float | None,
    energy_kev: float | None = None,
    energy_index: int | None = None,
    output_name: str | None = None,
) -> None:
    """One curve of an analysis.h5 as an ASWAXS-format .dat, with the CF / thickness of its row.

    *energy_kev*, *energy_index* and *output_name* replace the values read from the file
    (the viewer's series export numbers the curves by energy and names them itself).
    """
    source_h5 = Path(record.h5_path) if record.h5_path else Path("unknown_analysis.h5")
    override_energy = energy_kev
    energy_kev = np.nan
    header_info: dict[str, float | str | None] = {}
    if record.h5_path and source_h5.exists():
        with h5py.File(source_h5, "r") as handle:
            group = handle.get(record.group_path)
            if isinstance(group, h5py.Group):
                energy_kev, header_info = xanos_curve_header_info(handle, group, record.row)
    metadata_extra: dict[str, object] = {
        "viewer_label": label,
        "q_path": record.q_path,
        "i_path": record.i_path,
    }
    if record.sigma_path:
        metadata_extra["sigma_path"] = record.sigma_path
    if background_label is not None and background_factor is not None:
        metadata_extra["background_label"] = background_label
        metadata_extra["background_factor"] = float(background_factor)
    write_xanos_curve_file(
        _xanos_dat_path(path),
        q,
        intensity,
        sigma,
        analysis_h5=source_h5,
        h5_data_path=record.group_path,
        output_name=output_name or label,
        energy_index=int(energy_index) if energy_index is not None else (record.row or 0) + 1,
        energy_kev=energy_kev if override_energy is None else float(override_energy),
        cf=header_info.get("CF", 1.0),
        thickness=header_info.get("Thickness", 1.0),
        xrf_bkg=header_info.get("xrf_bkg", 0.0),
        metadata_extra=metadata_extra,
    )


def _xanos_dat_path(path: Path) -> Path:
    return path if path.suffix.lower() == ".dat" else path.with_suffix(".dat")


_subtract_background_curve = subtract_background_curve
_interpolate_to_q = interpolate_to_q


def add_h5_children(parent: QtWidgets.QTreeWidgetItem, group: h5py.Group | h5py.File, counter: dict[str, Any]) -> None:
    for name in sorted(group.keys()):
        if counter["items"] >= MAX_TREE_ITEMS:
            counter["truncated"] = True
            return
        child = group[name]
        counter["items"] += 1
        if isinstance(child, h5py.Group):
            item = QtWidgets.QTreeWidgetItem([name, "group", "", "", _attrs_preview(child)])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, child.name)
            parent.addChild(item)
            add_h5_children(item, child, counter)
        elif isinstance(child, h5py.Dataset):
            item = QtWidgets.QTreeWidgetItem([name, "dataset", str(child.shape), str(child.dtype), _dataset_preview(child)])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, child.name)
            parent.addChild(item)
            attrs = _attrs_preview(child)
            if attrs:
                attrs_item = QtWidgets.QTreeWidgetItem(["@attrs", "attrs", "", "", attrs])
                attrs_item.setData(0, QtCore.Qt.ItemDataRole.UserRole, child.name + "/@attrs")
                item.addChild(attrs_item)


def metadata_summary(handle: h5py.File) -> str:
    sections: list[str] = []

    def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
        if not isinstance(obj, h5py.Group):
            return
        base_name = name.rsplit("/", 1)[-1]
        if base_name not in METADATA_GROUP_NAMES and not name.endswith("original_metadata"):
            return
        lines = _metadata_group_lines(obj)
        if lines:
            sections.append(f"[/{name}]\n" + "\n".join(lines))

    handle.visititems(visitor)
    return "\n\n".join(sections) if sections else "No metadata/parameter groups found."


def _metadata_group_lines(group: h5py.Group, limit: int = 80) -> list[str]:
    lines: list[str] = []
    for key in sorted(group.keys()):
        child = group[key]
        if isinstance(child, h5py.Dataset):
            lines.append(f"{key}: {_dataset_metadata_value(child)}")
        elif isinstance(child, h5py.Group):
            scalar_children = [
                subkey
                for subkey in sorted(child.keys())
                if isinstance(child[subkey], h5py.Dataset) and (child[subkey].shape == () or child[subkey].size <= 8)
            ]
            if scalar_children:
                lines.append(f"{key}/: " + "; ".join(f"{subkey}={_dataset_metadata_value(child[subkey])}" for subkey in scalar_children[:8]))
        if len(lines) >= limit:
            lines.append("...")
            break
    return lines


def _dataset_metadata_value(dataset: h5py.Dataset) -> str:
    try:
        if dataset.shape == () or dataset.size <= 8:
            return _value_preview(dataset[()])
        if dataset.ndim == 1 and dataset.size <= 64 and np.issubdtype(dataset.dtype, np.number):
            # Per-energy values such as the XAnoS CF: show them all.
            return "[" + ", ".join(f"{value:.6g}" for value in np.asarray(dataset[()], dtype=float)) + "]"
    except Exception:  # noqa: BLE001
        pass
    return f"shape={dataset.shape}, dtype={dataset.dtype}"


def _curve_label(group: h5py.Group, y_name: str, row: int | None, energy: h5py.Dataset | None) -> str:
    base = _friendly_group_label(group.name)
    y_label = y_name if y_name != "I" else "I"
    if row is None:
        return f"{base} | {y_label}"
    energy_label = ""
    if isinstance(energy, h5py.Dataset) and energy.ndim <= 1 and row < energy.shape[0]:
        try:
            energy_value = float(energy[row])
            if np.isfinite(energy_value):
                energy_label = f" {energy_value:.4f} keV"
        except (TypeError, ValueError):
            energy_label = ""
    return f"{base} | {y_label} row {row + 1:03d}{energy_label}"


def _friendly_group_label(path: str) -> str:
    text = path.strip("/")
    replacements = {
        "entry/asaxs_outputs/": "ASAXS final / ",
        "entry/final/corrected_I_q_E": "Legacy final",
        "entry/process_01_reduction/data": "Detector group averages",
        "entry/process_02_background_subtraction/data": "Background corrected",
        "entry/process_03_glassy_carbon_normalization/data": "GC normalized",
        "entry/stitched_averages/curves/": "Stitched / ",
    }
    for old, new in replacements.items():
        if text.startswith(old):
            return text.replace(old, new, 1)
    return "/" + text


def _is_numeric_dataset(dataset: h5py.Dataset) -> bool:
    return np.issubdtype(dataset.dtype, np.number)


def _unique_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for h5_path in paths:
        resolved = h5_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(h5_path)
    return unique


def _source_label(root: Path, h5_path: Path) -> str:
    try:
        relative = h5_path.relative_to(root)
    except ValueError:
        relative = h5_path.name
    text = str(relative).replace("\\", "/")
    return text[:-3] if text.endswith(".h5") else text


def _curve_y_datasets(group: h5py.Group, q_dataset: h5py.Dataset) -> list[tuple[str, h5py.Dataset]]:
    candidates: list[tuple[str, h5py.Dataset]] = []
    for name in sorted(group.keys(), key=_y_dataset_sort_key):
        if group[name].name == q_dataset.name:
            continue
        if _is_error_dataset_name(name):
            continue
        child = group[name]
        if not isinstance(child, h5py.Dataset) or not _is_numeric_dataset(child):
            continue
        if not _is_curve_compatible(q_dataset, child):
            continue
        candidates.append((name, child))
    return candidates


def _q_dataset_for_group(group: h5py.Group) -> h5py.Dataset | None:
    for name in Q_DATASET_NAMES:
        child = group.get(name)
        if isinstance(child, h5py.Dataset) and _is_numeric_dataset(child) and _looks_like_q_grid(child):
            return child
    for name, child in group.items():
        if not isinstance(child, h5py.Dataset) or not _is_numeric_dataset(child) or not _looks_like_q_grid(child):
            continue
        lowered = name.lower()
        if lowered in {"q", "q_values", "q_grid"} or lowered.startswith(("q_inv", "q_a", "q_nm")):
            return child
    return None


def _looks_like_q_grid(dataset: h5py.Dataset) -> bool:
    return 1 <= dataset.ndim <= 2 and int(dataset.size) >= MIN_Q_GRID_POINTS


def _is_curve_compatible(q_dataset: h5py.Dataset, y_dataset: h5py.Dataset) -> bool:
    if y_dataset.ndim == 0 or y_dataset.ndim > 2:
        return False
    q_shape = q_dataset.shape
    y_shape = y_dataset.shape
    if q_dataset.ndim == 1 and y_dataset.ndim == 1:
        return q_shape[0] == y_shape[0]
    if q_dataset.ndim == 2 and y_dataset.ndim == 2:
        return q_shape == y_shape
    if q_dataset.ndim == 2 and y_dataset.ndim == 1:
        return q_shape[1] == y_shape[0]
    if q_dataset.ndim == 1 and y_dataset.ndim == 2:
        return q_shape[0] == y_shape[1]
    return False


def _curve_row_count(q_dataset: h5py.Dataset, y_dataset: h5py.Dataset) -> int:
    if _dataset_has_curve_rows(y_dataset):
        return int(y_dataset.shape[0])
    if q_dataset.ndim == 2 and y_dataset.ndim == 1:
        return 1
    return 1


def _dataset_has_curve_rows(dataset: h5py.Dataset) -> bool:
    return dataset.ndim == 2


def _matching_sigma_path(group: h5py.Group, y_name: str, y_shape: tuple[int, ...]) -> str | None:
    candidates = []
    if y_name == "I":
        candidates.extend(["sigma_I", "I_error", "error"])
    elif y_name.startswith("I_"):
        candidates.append("sigma_" + y_name[2:])
    elif y_name.startswith("intensity"):
        candidates.append(y_name.replace("intensity", "sigma", 1))
    for candidate in candidates:
        child = group.get(candidate)
        if isinstance(child, h5py.Dataset) and _is_numeric_dataset(child) and child.shape == y_shape:
            return child.name
    return None


def _is_error_dataset_name(name: str) -> bool:
    lowered = name.lower()
    return lowered in {"sigma", "sigma_i", "i_error", "error", "errors"} or lowered.startswith(("sigma_", "error_"))


def _y_dataset_sort_key(name: str) -> tuple[int, str]:
    if name == "I":
        return (0, name)
    if name.startswith("I_"):
        return (1, name)
    if name.startswith("sigma"):
        return (2, name)
    return (3, name)


def _stage_sort_key(path: str, y_name: str) -> tuple[int, str, str]:
    order = [
        "asaxs_outputs",
        "/final/",
        "process_03_glassy_carbon_normalization",
        "process_02_background_subtraction",
        "stitched_averages",
        "process_01_reduction",
    ]
    rank = next((index for index, token in enumerate(order) if token in path), len(order))
    return (rank, path, y_name)


def _attrs_preview(obj: h5py.Group | h5py.Dataset | h5py.File) -> str:
    parts: list[str] = []
    for key in sorted(obj.attrs.keys()):
        parts.append(f"{key}={_value_preview(obj.attrs[key])}")
        if len(parts) >= 8:
            parts.append("...")
            break
    return "; ".join(parts)


def _dataset_preview(dataset: h5py.Dataset) -> str:
    attrs = _attrs_preview(dataset)
    if dataset.size == 0:
        return attrs
    preview = ""
    if dataset.shape == () or dataset.size <= 8:
        try:
            preview = _value_preview(dataset[()])
        except Exception:  # noqa: BLE001
            preview = ""
    if attrs and preview:
        return f"{preview}; attrs: {attrs}"
    return preview or attrs


def _value_preview(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    array = np.asarray(value)
    if array.shape == ():
        scalar = array.item()
        if isinstance(scalar, bytes):
            return scalar.decode("utf-8", errors="replace")
        return str(scalar)
    flat = array.reshape(-1)
    shown = ", ".join(_value_preview(item) for item in flat[:4])
    suffix = ", ..." if flat.size > 4 else ""
    return f"[{shown}{suffix}]"
