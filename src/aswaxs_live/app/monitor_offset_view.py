"""Review Monitor Offset: the block fits and the b = b0 - a*c fit stored by a detector's reduction."""

from __future__ import annotations

import html

import numpy as np
import pyqtgraph as pg

from aswaxs_live.app.cursor_readout import CursorReadout, attach_pyqtgraph
from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.reduction.monitor_offset import StoredMonitorLinearity, read_monitor_linearity
from aswaxs_live.workflows.task import TaskSpec

USED_COLOR = "#2563eb"
UNUSED_COLOR = "#9ca3af"
FIT_COLOR = "#dc2626"


class MonitorOffsetDialog(QtWidgets.QDialog):
    """Per detector and gain setting: monitor vs. reference with each block's line drawn to zero,
    and b against a with the b0 - a*c line; the numbers and the task's setting."""

    def __init__(self, task: TaskSpec, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.task = task
        self.records: dict[str, StoredMonitorLinearity] = {}
        for detector in task.active_detectors():
            stored = read_monitor_linearity(task.detector_analysis_h5_path(detector))
            if stored is not None:
                self.records[detector] = stored
        self.setWindowTitle(f"Monitor Offset · {task.task_name}")
        self.resize(1300, 760)
        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(QtWidgets.QLabel("Detector"))
        self.detector_combo = QtWidgets.QComboBox()
        self.detector_combo.addItems(list(self.records))
        top.addWidget(self.detector_combo)
        top.addWidget(QtWidgets.QLabel("Gain setting"))
        self.setting_combo = QtWidgets.QComboBox()
        self.setting_combo.setMinimumWidth(260)
        top.addWidget(self.setting_combo)
        top.addStretch(1)
        self.info_label = QtWidgets.QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.info_label)
        plots = pg.GraphicsLayoutWidget()
        plots.setBackground("w")
        layout.addWidget(plots, 1)
        self.cursor_readout = CursorReadout()
        attach_pyqtgraph(plots, self.cursor_readout)
        layout.addWidget(self.cursor_readout)
        self.line_plot = plots.addPlot(title="Monitor vs. reference (blocks with a beam change; lines drawn to zero)")
        self.offset_plot = plots.addPlot(title="Block intercept b vs. slope a")
        for plot in (self.line_plot, self.offset_plot):
            plot.showGrid(x=True, y=True, alpha=0.25)
        self.offset_plot.setLabel("bottom", "slope a")
        self.offset_plot.setLabel("left", "intercept b (counts)")
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.detector_combo.currentIndexChanged.connect(self._fill_settings)
        self.setting_combo.currentIndexChanged.connect(self._draw)
        self._fill_settings()

    def _setting_text(self) -> str:
        mode = self.task.monitor_offset_mode
        if mode == "manual":
            return f"manual b0 Pil300K {self.task.pil300k_monitor_offset:g}, Eig1M {self.task.eig1m_monitor_offset:g} counts"
        if mode == "auto":
            return f"auto (fit vs {self.task.monitor_reference_key}, applied if it passes the checks)"
        return "off"

    def _fill_settings(self, *_args) -> None:
        self.setting_combo.blockSignals(True)
        self.setting_combo.clear()
        stored = self.records.get(self.detector_combo.currentText())
        if stored is not None:
            self.setting_combo.addItems([row["setting"] for row in stored.settings])
        self.setting_combo.blockSignals(False)
        self._draw()

    def _draw(self, *_args) -> None:
        self.line_plot.clear()
        self.offset_plot.clear()
        stored = self.records.get(self.detector_combo.currentText())
        task_line = f"Task setting: {html.escape(self._setting_text())} (a change applies on Redo Analysis)."
        if stored is None:
            self.info_label.setText(
                "No monitor-offset record: the task ran with the offset off, or before 6.21.0. " + task_line
            )
            return
        row_index = max(0, self.setting_combo.currentIndex())
        if row_index >= len(stored.settings):
            self.info_label.setText(task_line)
            return
        setting = stored.settings[row_index]
        lines = [
            f"<b>{html.escape(stored.monitor_key)}</b> vs reference <b>{html.escape(stored.reference_key)}</b>, "
            f"{html.escape(setting['setting'])}: <b>{html.escape(setting['status'])}</b>",
        ]
        if setting["status"] == "fitted":
            lines.append(
                f"b0 = {setting['b0']:.1f} ± {setting['b0_sigma']:.1f} counts (normalization monitor), "
                f"c = {setting['c']:.1f} ± {setting['c_sigma']:.1f} counts (reference), rms {setting['rms']:.1f}."
            )
        applied = setting["b0_applied"]
        how = {"fit": "this run's fit", "manual": "manual value"}.get(stored.source, "")
        lines.append(
            f"Applied in this reduction: <b>{applied:.1f} counts</b> ({how})" if applied
            else "Applied in this reduction: <b>none</b>" + (f" — {html.escape(setting['reason'])}" if setting["reason"] else "")
        )
        lines.extend(f"<span style='color:#b00020'><b>Warning:</b> {html.escape(text)}</span>" for text in stored.warnings)
        lines.append(task_line)
        self.info_label.setText("<br>".join(lines))

        blocks = stored.blocks
        in_setting = np.flatnonzero(np.asarray(blocks.get("setting_index", []), dtype=int) == row_index)
        frames = stored.frames
        frame_block = np.asarray(frames.get("block", []), dtype=int)
        self.line_plot.setLabel("bottom", f"{stored.reference_key} (counts)")
        self.line_plot.setLabel("left", f"{stored.monitor_key} (counts)")
        x_max = 0.0
        for block in in_setting:
            rows = frame_block == block
            reference = np.asarray(frames["reference"], dtype=float)[rows]
            monitor = np.asarray(frames["monitor"], dtype=float)[rows]
            if not reference.size:
                continue
            used = bool(blocks["used"][block])
            color = USED_COLOR if used else UNUSED_COLOR
            self.line_plot.plot(reference, monitor, pen=None, symbol="o", symbolSize=4, symbolBrush=color, symbolPen=None)
            x_end = float(reference.max())
            x_max = max(x_max, x_end)
            a, b = float(blocks["a"][block]), float(blocks["b"][block])
            self.line_plot.plot([0.0, x_end], [b, a * x_end + b], pen=pg.mkPen(color, width=1))
        if x_max:
            self.line_plot.setXRange(0.0, x_max * 1.02)
        a_values = np.asarray(blocks.get("a", []), dtype=float)[in_setting]
        b_values = np.asarray(blocks.get("b", []), dtype=float)[in_setting]
        used = np.asarray(blocks.get("used", []), dtype=bool)[in_setting]
        if a_values.size:
            for mask, color in ((used, USED_COLOR), (~used, UNUSED_COLOR)):
                if np.any(mask):
                    self.offset_plot.plot(a_values[mask], b_values[mask], pen=None, symbol="o", symbolSize=7, symbolBrush=color, symbolPen=None)
            if setting["status"] == "fitted":
                x = np.linspace(0.0, float(a_values.max()) * 1.05, 2)
                self.offset_plot.plot(x, setting["b0"] - setting["c"] * x, pen=pg.mkPen(FIT_COLOR, width=2))


def open_monitor_offset_dialog(task: TaskSpec, parent: QtWidgets.QWidget | None = None) -> None:
    dialog = MonitorOffsetDialog(task, parent)
    dialog.exec()
