"""Frame Outliers review: intensity against energy per group, flagged energies, a person's choice."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from aswaxs_live.app.qt import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from aswaxs_live.app.cursor_readout import CursorReadout, attach_pyqtgraph

from aswaxs_live.reduction.energy_trend import CHOICE_ALL_FRAMES, excess_text
from aswaxs_live.workflows.frame_review import (
    STATUS_TEXT,
    EnergyReview,
    FrameReview,
    GroupReview,
    choice_from_text,
    choice_key,
    choice_to_text,
    load_frame_review,
    neighbour_averages,
    population_curves,
)
from aswaxs_live.workflows.task import TaskSpec


POPULATION_COLORS = ("#d97706", "#059669", "#7c3aed", "#db2777", "#0891b2")
KEPT_COLOR = "#2563eb"
REJECTED_COLOR = "#dc2626"
FLAG_COLOR = (217, 119, 6, 55)
PANEL_COLUMNS = 3


def _population_color(index: int) -> str:
    return "#6b7280" if index < 0 else POPULATION_COLORS[index % len(POPULATION_COLORS)]


class FrameOutlierDialog(QtWidgets.QDialog):
    """Shows every frame's integrated intensity against energy for each group of one detector,
    lists the energies the energy-trend check flagged (or where frames split into populations),
    and lets a person choose which population each listed energy uses. Choices are saved to the
    task; Redo Analysis applies them."""

    def __init__(self, task: TaskSpec, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.task = task
        self.choices: dict[str, str] = dict(task.population_choices)
        self.saved = False
        self.review: FrameReview | None = None
        self._panels: dict[int, pg.PlotItem] = {}
        self._highlight_items: list[object] = []
        self._rows: list[tuple[GroupReview, EnergyReview]] = []
        self.setWindowTitle(f"Frame Outliers · {task.task_name}")
        self.resize(1500, 950)

        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(QtWidgets.QLabel("Detector"))
        self.detector_combo = QtWidgets.QComboBox()
        for detector in task.active_detectors():
            if task.detector_analysis_h5_path(detector).exists():
                self.detector_combo.addItem(detector)
        self.detector_combo.currentTextChanged.connect(self.load_detector)
        top.addWidget(self.detector_combo)
        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setWordWrap(True)
        top.addWidget(self.summary_label, 1)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        layout.addWidget(splitter, 1)
        self.trend_view = pg.GraphicsLayoutWidget()
        self.trend_view.setBackground("w")
        splitter.addWidget(self.trend_view)

        lower = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(lower)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Group", "Energy (keV)", "Check", "Populations (frames)", "Off trend", "Use"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._show_selected_row)
        lower.addWidget(self.table)
        self.curve_plot = pg.PlotWidget()
        self.curve_plot.setBackground("w")
        self.curve_plot.setLogMode(x=True, y=True)
        self.curve_plot.showGrid(x=True, y=True, alpha=0.2)
        self.curve_plot.setLabel("bottom", "q (Å⁻¹)")
        self.curve_plot.setLabel("left", "I(q), monitor normalized")
        self.curve_legend = self.curve_plot.addLegend(offset=(8, 8))
        lower.addWidget(self.curve_plot)
        lower.setSizes([800, 600])
        splitter.setSizes([560, 360])
        self.cursor_readout = CursorReadout()
        attach_pyqtgraph(self.trend_view, self.cursor_readout)
        attach_pyqtgraph(self.curve_plot, self.cursor_readout)
        layout.addWidget(self.cursor_readout)

        note = QtWidgets.QLabel(
            "Each point is one frame: ∫ I dq after monitor normalization. Blue = kept, red × = rejected, "
            "black diamond = mean of kept frames, orange band = listed energy. Populations are frames that "
            "agree within their noise. Choose which population an energy uses (1 = largest); the "
            "within-energy outlier filter is then run around it. Saved choices apply on Redo Analysis."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #444;")
        layout.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox()
        self.save_button = buttons.addButton("Save Choices", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        self.reset_button = buttons.addButton("All Automatic", QtWidgets.QDialogButtonBox.ButtonRole.ResetRole)
        close = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Close)
        self.save_button.clicked.connect(self._save)
        self.reset_button.clicked.connect(self._reset_detector_choices)
        close.clicked.connect(self.reject)
        layout.addWidget(buttons)

        if self.detector_combo.count():
            self.load_detector(self.detector_combo.currentText())
        else:
            self.summary_label.setText("No detector analysis file yet: run the task first.")
            self.save_button.setEnabled(False)

    # --- loading -------------------------------------------------------------------------
    def load_detector(self, detector: str) -> None:
        if not detector:
            return
        path = self.task.detector_analysis_h5_path(detector)
        try:
            self.review = load_frame_review(path, detector, self.task)
        except (OSError, KeyError, ValueError) as exc:
            self.review = None
            self.summary_label.setText(f"Could not read {path.name}: {exc}")
            self.trend_view.clear()
            self.table.setRowCount(0)
            return
        self._draw_panels()
        self._fill_table()
        self._show_selected_row()  # selecting row 0 again sends no signal after a detector switch
        flagged = len(self._rows)
        older = (
            ""
            if self.review.trend_checked
            else " Reduced before the energy-trend check: the check was run now for display only; "
            "Redo Analysis applies it."
        )
        self.summary_label.setText(
            f"{path.name}: {len(self.review.groups)} groups, {flagged} "
            f"{'energy' if flagged == 1 else 'energies'} listed "
            f"(flagged by the trend or split into populations).{older}"
        )

    def _draw_panels(self) -> None:
        self.trend_view.clear()
        self._panels.clear()
        self._highlight_items.clear()
        assert self.review is not None
        for position, group in enumerate(self.review.groups):
            plot = self.trend_view.addPlot(row=position // PANEL_COLUMNS, col=position % PANEL_COLUMNS, title=group.title)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setLabel("bottom", "E (keV)")
            if position % PANEL_COLUMNS == 0:
                plot.setLabel("left", "∫ I dq per frame")
            plot.getAxis("left").enableAutoSIPrefix(False)
            self._panels[group.group_index] = plot
            kept_x, kept_y, bad_x, bad_y, mean_x, mean_y = [], [], [], [], [], []
            for energy in group.energies:
                if energy.flagged and np.isfinite(energy.energy_kev):
                    band = pg.InfiniteLine(pos=energy.energy_kev, angle=90, pen=pg.mkPen(FLAG_COLOR, width=9))
                    plot.addItem(band)
                finite = np.isfinite(energy.total)
                kept = finite & energy.accepted
                bad = finite & ~energy.accepted
                kept_x.extend([energy.energy_kev] * int(kept.sum()))
                kept_y.extend(energy.total[kept].tolist())
                bad_x.extend([energy.energy_kev] * int(bad.sum()))
                bad_y.extend(energy.total[bad].tolist())
                if kept.any():
                    mean_x.append(energy.energy_kev)
                    mean_y.append(float(np.mean(energy.total[kept])))
            plot.addItem(pg.ScatterPlotItem(kept_x, kept_y, size=4, pen=None, brush=pg.mkBrush(37, 99, 235, 110)))
            plot.addItem(pg.ScatterPlotItem(bad_x, bad_y, size=8, symbol="x", pen=pg.mkPen(REJECTED_COLOR), brush=None))
            plot.addItem(pg.PlotDataItem(mean_x, mean_y, pen=pg.mkPen("#9ca3af", width=1)))
            plot.addItem(pg.ScatterPlotItem(mean_x, mean_y, size=7, symbol="d", pen=pg.mkPen("k"), brush=pg.mkBrush("k")))

    def _fill_table(self) -> None:
        assert self.review is not None
        self._rows = self.review.flagged()
        self.table.setRowCount(max(1, len(self._rows)))
        if not self._rows:
            item = QtWidgets.QTableWidgetItem("No flagged energies: every group follows its trend with one population.")
            self.table.setItem(0, 0, item)
            self.table.setSpan(0, 0, 1, 6)
            return
        self.table.clearSpans()
        for row, (group, energy) in enumerate(self._rows):
            sizes = ", ".join(f"{index + 1}: {size}" for index, size in enumerate(energy.population_sizes)) or "-"
            off = excess_text(energy.excess)
            cells = [group.title, f"{energy.energy_kev:.4f}", STATUS_TEXT.get(energy.status, energy.status), sizes, off]
            for column, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if column == 2 and energy.status not in ("", "trend_not_checked"):
                    item.setForeground(QtGui.QBrush(QtGui.QColor("#b45309")))
                self.table.setItem(row, column, item)
            combo = QtWidgets.QComboBox()
            combo.addItem("Automatic (trend)", None)
            for index, size in enumerate(energy.population_sizes):
                median = energy.population_median(index)
                used = " · used now" if index == energy.chosen_population else ""
                combo.addItem(f"Population {index + 1}: {size} frames, ∫I {median:.4g}{used}", index)
            used_all = " · used now" if energy.chosen_population == CHOICE_ALL_FRAMES else ""
            combo.addItem(f"All frames (plain filter){used_all}", CHOICE_ALL_FRAMES)
            current = choice_from_text(self.choices.get(choice_key(self.review.detector, group.group_index, energy.energy_index)))
            position = combo.findData(current) if current is not None else 0
            combo.setCurrentIndex(max(0, position))
            combo.currentIndexChanged.connect(lambda _index, r=row, c=combo: self._choice_changed(r, c))
            self.table.setCellWidget(row, 5, combo)
        self.table.selectRow(0)

    # --- interaction -----------------------------------------------------------------------
    def _choice_changed(self, row: int, combo: QtWidgets.QComboBox) -> None:
        assert self.review is not None
        group, energy = self._rows[row]
        key = choice_key(self.review.detector, group.group_index, energy.energy_index)
        text = choice_to_text(combo.currentData())
        if text is None:
            self.choices.pop(key, None)
        else:
            self.choices[key] = text

    def _reset_detector_choices(self) -> None:
        if self.review is None:
            return
        prefix = f"{self.review.detector}:"
        self.choices = {key: value for key, value in self.choices.items() if not key.startswith(prefix)}
        for row in range(len(self._rows)):
            combo = self.table.cellWidget(row, 5)
            if isinstance(combo, QtWidgets.QComboBox):
                combo.setCurrentIndex(0)

    def _show_selected_row(self) -> None:
        for plot, item in self._highlight_items:
            plot.removeItem(item)
        self._highlight_items.clear()
        self.curve_plot.clear()
        self.curve_legend.clear()
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows or self.review is None or not self._rows:
            return
        group, energy = self._rows[rows[0].row()]
        plot = self._panels.get(group.group_index)
        if plot is not None:
            for label in sorted(set(energy.population.tolist())):
                mask = (energy.population == label) & np.isfinite(energy.total)
                if not mask.any():
                    continue
                scatter = pg.ScatterPlotItem(
                    [energy.energy_kev] * int(mask.sum()),
                    energy.total[mask].tolist(),
                    size=9,
                    pen=pg.mkPen("k", width=0.5),
                    brush=pg.mkBrush(_population_color(label)),
                )
                plot.addItem(scatter)
                self._highlight_items.append((plot, scatter))
        q, means = population_curves(self.review.path, energy.energy_index, group.group_index, energy.population)
        for label, mean in means.items():
            positive = np.isfinite(q) & np.isfinite(mean) & (q > 0) & (mean > 0)
            name = "frames in no population" if label < 0 else f"population {label + 1} ({int(np.sum(energy.population == label))} frames)"
            self.curve_plot.plot(q[positive], mean[positive], pen=pg.mkPen(_population_color(label), width=2), name=name)
        for neighbour_energy, q, intensity in neighbour_averages(self.review.path, group, energy.energy_index):
            positive = np.isfinite(q) & np.isfinite(intensity) & (q > 0) & (intensity > 0)
            self.curve_plot.plot(
                q[positive], intensity[positive], pen=pg.mkPen("#111827", width=2, style=QtCore.Qt.PenStyle.DashLine),
                name=f"average at {neighbour_energy:.4f} keV",
            )
        self.curve_plot.setTitle(f"{group.title} · {energy.energy_kev:.4f} keV")

    def _save(self) -> None:
        changed = self.choices != dict(self.task.population_choices)
        self.task.population_choices = dict(sorted(self.choices.items()))
        self.saved = changed
        if changed:
            QtWidgets.QMessageBox.information(
                self,
                "Frame Outliers",
                "Choices saved to the task. Use Redo Analysis on this task to apply them "
                "(until then the queue warns that the reduction settings changed).",
            )
        self.accept()


def open_frame_outlier_dialog(task: TaskSpec, parent: QtWidgets.QWidget | None = None) -> bool:
    """Open the review; True when the task's choices changed and should be saved."""
    dialog = FrameOutlierDialog(task, parent)
    dialog.exec()
    return dialog.saved
