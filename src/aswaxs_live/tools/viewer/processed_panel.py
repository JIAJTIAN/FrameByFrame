"""The Processed list: averages and background-subtracted curves made in this session."""

from __future__ import annotations

from pathlib import Path

from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets, Signal

from aswaxs_live.tools.viewer.curves import ViewCurve
from aswaxs_live.tools.viewer.processed_file import load_processed, save_processed

INDEX_ROLE = QtCore.Qt.ItemDataRole.UserRole
PROCESSED_FILTER = "HDF5 files (*.h5 *.hdf5)"


def _tooltip(curve: ViewCurve) -> str:
    lines = [curve.label]
    if curve.inputs:
        lines.append("Inputs: " + "; ".join(curve.inputs[:12]) + (" …" if len(curve.inputs) > 12 else ""))
    if curve.background_label:
        lines.append(f"Background: {curve.background_label} × {curve.background_factor:.5g}")
    if curve.energy_kev is not None:
        lines.append(f"Energy: {curve.energy_kev:.4f} keV")
    lines.append(f"Normalization: {curve.level}")
    return "\n".join(lines)


class ProcessedPanel(QtWidgets.QWidget):
    selection_changed = Signal()
    activated = Signal()
    status = Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.curves: list[ViewCurve] = []
        self.unsaved = False
        self.background_ids: set[int] = set()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.count_label = QtWidgets.QLabel("Averages and subtractions appear here.")
        self.count_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.save_button = QtWidgets.QToolButton()
        self.save_button.setText("Save…")
        self.save_button.setToolTip("Save the Processed list to one HDF5 file (Open… under Files reads it back).")
        self.save_button.clicked.connect(self.browse_save)
        self.remove_button = QtWidgets.QToolButton()
        self.remove_button.setText("Remove")
        self.remove_button.setToolTip("Remove the selected processed curves from the list.")
        self.remove_button.clicked.connect(self.remove_selected)
        row.addWidget(self.count_label, 1)
        row.addWidget(self.save_button)
        row.addWidget(self.remove_button)
        layout.addLayout(row)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Curve", "Kind"])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setTextElideMode(QtCore.Qt.TextElideMode.ElideMiddle)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemSelectionChanged.connect(self.selection_changed)
        self.tree.itemDoubleClicked.connect(lambda _item, _column: self.activated.emit())
        delete_shortcut = QtGui.QShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Delete), self.tree)
        delete_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        delete_shortcut.activated.connect(self.remove_selected)
        layout.addWidget(self.tree, 1)

    def _refill(self, select: list[int] | None = None) -> None:
        blocker = QtCore.QSignalBlocker(self.tree)
        self.tree.clear()
        for index, curve in enumerate(self.curves):
            mark = "[BG] " if id(curve) in self.background_ids else ""
            item = QtWidgets.QTreeWidgetItem([f"{mark}{curve.label}", curve.kind])
            item.setData(0, INDEX_ROLE, index)
            item.setToolTip(0, _tooltip(curve))
            if mark:
                item.setBackground(0, QtGui.QColor("#fff2a8"))
            self.tree.addTopLevelItem(item)
            if select and index in select:
                item.setSelected(True)
        del blocker
        self.count_label.setText(f"{len(self.curves)} curve(s)" + (" (not saved)" if self.unsaved else ""))

    def add(self, curves: list[ViewCurve], *, from_file: bool = False) -> None:
        if not curves:
            return
        start = len(self.curves)
        self.curves.extend(curves)
        if not from_file:
            self.unsaved = True
        self._refill(select=list(range(start, len(self.curves))) if not from_file else None)
        self.selection_changed.emit()

    def selected_indices(self) -> list[int]:
        return sorted(int(item.data(0, INDEX_ROLE)) for item in self.tree.selectedItems())

    def selected_curves(self) -> list[ViewCurve]:
        return [self.curves[index] for index in self.selected_indices()]

    def select_all(self) -> None:
        self.tree.selectAll()

    def clear_selection(self) -> None:
        self.tree.clearSelection()

    def set_background_curves(self, curves: list[ViewCurve]) -> None:
        self.background_ids = {id(curve) for curve in curves}
        self._refill(select=self.selected_indices())

    def remove_selected(self) -> None:
        chosen = set(self.selected_indices())
        if not chosen:
            self.status.emit("Select the processed curves to remove.")
            return
        self.curves = [curve for index, curve in enumerate(self.curves) if index not in chosen]
        self._refill()
        self.selection_changed.emit()
        self.status.emit(f"Removed {len(chosen)} processed curve(s).")

    def save(self, path: str | Path) -> None:
        save_processed(path, self.curves)
        self.unsaved = False
        self._refill(select=self.selected_indices())

    def open(self, path: str | Path) -> None:
        self.add(load_processed(path), from_file=True)

    def browse_save(self) -> None:
        if not self.curves:
            self.status.emit("The Processed list is empty.")
            return
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the Processed list", str(Path.home() / "processed_curves.h5"), PROCESSED_FILTER
        )
        if not target:
            return
        try:
            self.save(target)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Not saved", str(exc))
            return
        self.status.emit(f"Saved {len(self.curves)} processed curve(s) to {target}.")
