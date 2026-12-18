"""6.21.2: every plot shows the cursor position (and nearest point / pixel value) under it."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from aswaxs_live.app.qt import QtCore, QtWidgets  # first: selects PySide6 for matplotlib and pyqtgraph

import h5py
import numpy as np
import pyqtgraph as pg
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from aswaxs_live.app.cursor_readout import EMPTY_TEXT, CursorReadout, attach_matplotlib, attach_pyqtgraph


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _hover_matplotlib(canvas, axes, x: float, y: float) -> None:
    canvas.draw()
    px, py = axes.transData.transform((x, y))
    canvas.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", canvas, px, py))


def _hover_pyqtgraph(widget, plot, x: float, y: float) -> None:
    """Move to view coordinates (log10 on a log axis) of *plot*."""
    _app().processEvents()
    widget.scene().sigMouseMoved.emit(plot.getViewBox().mapViewToScene(QtCore.QPointF(x, y)))


def _shown(widget, size=(700, 500)):
    widget.resize(*size)
    widget.show()
    _app().processEvents()
    return widget


def test_matplotlib_log_axes_read_real_values_and_the_nearest_curve() -> None:
    _app()
    figure = Figure(figsize=(6, 4))
    canvas = _shown(FigureCanvas(figure))
    axes = figure.add_subplot(111)
    q = np.geomspace(0.01, 0.5, 40)
    axes.loglog(q, 1e3 * q**-2, label="Au 5 nm")
    axes.set_xlabel("q (Å$^{-1}$)")
    axes.set_ylabel("I(q) (a.u.)")
    readout = CursorReadout()
    attach_matplotlib(canvas, readout)

    _hover_matplotlib(canvas, axes, q[20], 1e3 * q[20] ** -2)
    text = readout.text()
    assert text.startswith(f"q = {q[20]:.6g}, I(q) = ")
    assert f"nearest q = {q[20]:.6g}" in text and "(Au 5 nm)" in text

    _hover_matplotlib(canvas, axes, 0.02, 1e7)  # far from the curve: position only
    assert "nearest" not in readout.text() and readout.text().startswith("q = 0.02, I(q) = 1e+07")
    canvas.callbacks.process("figure_leave_event", MouseEvent("figure_leave_event", canvas, 0, 0))
    assert readout.text() == EMPTY_TEXT


def test_matplotlib_image_shows_the_pixel_value_and_gaps() -> None:
    _app()
    figure = Figure(figsize=(5, 5))
    canvas = _shown(FigureCanvas(figure), (500, 500))
    axes = figure.add_subplot(111)
    image = np.arange(100, dtype=float).reshape(10, 10)
    image[2, 3] = np.nan  # detector gap
    axes.imshow(image, origin="upper")
    axes.set_title("Eig1M")
    readout = CursorReadout()
    attach_matplotlib(canvas, readout)

    _hover_matplotlib(canvas, axes, 7, 4)
    assert readout.text() == "Eig1M: column = 7, row = 4 | value = 47"
    _hover_matplotlib(canvas, axes, 3, 2)
    assert readout.text().endswith("value = masked/gap")


def test_pyqtgraph_log_plot_reads_real_values_and_names_the_nearest_curve() -> None:
    _app()
    widget = _shown(pg.PlotWidget())
    widget.setLogMode(x=True, y=True)
    widget.setLabel("bottom", "q (Å⁻¹)")
    widget.setLabel("left", "I(q), monitor normalized")
    q = np.geomspace(0.01, 0.5, 40)
    widget.plot(q, 5.0 * q**-3, name="solvent G14")
    widget.getPlotItem().getViewBox().autoRange()
    readout = CursorReadout()
    attach_pyqtgraph(widget, readout)

    _hover_pyqtgraph(widget, widget.getPlotItem(), np.log10(q[10]), np.log10(5.0 * q[10] ** -3))
    text = readout.text()
    assert text.startswith(f"q = {q[10]:.6g}, I(q) = ")
    assert f"nearest q = {q[10]:.6g}" in text and "(solvent G14)" in text


def test_pyqtgraph_layout_names_the_plot_under_the_cursor() -> None:
    _app()
    layout = _shown(pg.GraphicsLayoutWidget(), (900, 400))
    left = layout.addPlot(title="Monitor vs. reference")
    right = layout.addPlot(title="G4 sample (s1)")
    right.plot([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
    for plot in (left, right):
        plot.getViewBox().autoRange()
    readout = CursorReadout()
    attach_pyqtgraph(layout, readout)

    _hover_pyqtgraph(layout, right, 2.0, 20.0)
    assert readout.text().startswith("G4 sample (s1): x = 2, y = 20 | nearest x = 2, y = 20")


def test_every_window_plot_has_a_readout(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.tools.iq_viewer.qc_widget import FrameStabilityWidget
    from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace

    _app()
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    window = dashboard.DashboardWindow()
    assert isinstance(window.current_curve_cursor, CursorReadout)
    window.close()

    qc = FrameStabilityWidget()
    assert isinstance(qc.cursor_readout, CursorReadout) and not qc.toolbar.coordinates
    qc.close()

    workspace = _shown(OnlineAnalysisWorkspace(), (1000, 700))
    workspace.set_detectors(("Pil300K",))  # one detector: each curve is plotted as it arrives
    q = np.geomspace(0.01, 0.4, 30)
    workspace.add_curve({
        "detector": "Pil300K", "energy_index": 1, "sequence_index": 1, "group_index": 1, "frame_index": 1,
        "source_path": "X_S_0007_0001.h5", "scan_id": "7", "q": q, "intensity": 1.0 / q, "sigma": 0.01 / q,
    })
    workspace.flush_display()
    _hover_matplotlib(workspace.curve_canvas, workspace.curve_axis, q[5], 1.0 / q[5])
    assert workspace.curve_cursor.text().startswith(f"q = {q[5]:.6g}")
    assert "nearest" in workspace.curve_cursor.text() and "X_S_0007_0001.h5" in workspace.curve_cursor.text()
    assert isinstance(workspace.image_cursor, CursorReadout)
    workspace.close()


def test_review_dialogs_have_a_readout(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.monitor_offset_view import MonitorOffsetDialog
    from aswaxs_live.reduction import monitor_offset as mo
    from test_monitor_offset import _qtask, _table

    _app()
    task = _qtask(output_dir=str(tmp_path), detector_mode="waxs")
    path = task.detector_analysis_h5_path("Eig1M")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_group("entry/process_01_reduction")
    result = mo.measure_monitor_offset(_table(), mode=mo.MODE_AUTO, monitor_key="WPDS", report_groups={2: "s1"})
    mo.write_monitor_linearity(path, "/entry/process_01_reduction", result)
    dialog = _shown(MonitorOffsetDialog(task), (1100, 700))
    plots = dialog.findChild(pg.GraphicsLayoutWidget)
    view = dialog.offset_plot.getViewBox().viewRange()
    _hover_pyqtgraph(plots, dialog.offset_plot, sum(view[0]) / 2, sum(view[1]) / 2)
    assert dialog.cursor_readout.text().startswith("Block intercept b vs. slope a: slope a = ")
    assert "intercept b = " in dialog.cursor_readout.text()
    dialog.close()


def test_frame_outlier_review_has_a_readout(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app.frame_outlier_dialog import FrameOutlierDialog
    from test_frame_outlier_review import _task, _write_analysis

    _app()
    task = _task(tmp_path)
    _write_analysis(tmp_path, monkeypatch, task)
    dialog = _shown(FrameOutlierDialog(task), (1200, 900))
    plots = [item for item in dialog.trend_view.ci.items if isinstance(item, pg.PlotItem)]
    view = plots[0].getViewBox().viewRange()
    _hover_pyqtgraph(dialog.trend_view, plots[0], sum(view[0]) / 2, sum(view[1]) / 2)
    title = plots[0].titleLabel.text
    assert dialog.cursor_readout.text().startswith(f"{title}: ")
    dialog.close()
