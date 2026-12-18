"""Cursor position readout shared by every plot (6.21.2).

A :class:`CursorReadout` label under a plot shows, while the mouse is over an
axes, the cursor position in data units, the nearest plotted point (within
``NEAR_PIXELS`` on screen) with its curve name, and on images the pixel value.
Log axes are read as their real values, not log10. Works for matplotlib
canvases (:func:`attach_matplotlib`) and pyqtgraph plots (:func:`attach_pyqtgraph`).
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np

from aswaxs_live.app.qt import QtCore, QtWidgets

NEAR_PIXELS = 15.0
EMPTY_TEXT = "Cursor: move over a plot to read its position."


def _number(value: float) -> str:
    return f"{value:.6g}"


def _name(label: str, fallback: str) -> str:
    """Short axis name: the label without units, LaTeX or HTML."""
    text = str(label or "").replace("$", "")
    for mark in (" (", "[", " /", ", "):
        text = text.split(mark)[0]
    text = text.replace("<", " ").strip()
    return text or fallback


class CursorReadout(QtWidgets.QLabel):
    """One-line, selectable readout label placed under a plot."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(EMPTY_TEXT, parent)
        self.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.setStyleSheet("color: #374151; font-family: Consolas, 'Courier New', monospace;")
        self.setToolTip("Cursor position in data units; 'nearest' is the closest plotted point on screen.")

    def clear_position(self) -> None:
        self.setText(EMPTY_TEXT)

    def show_position(
        self,
        x_name: str,
        x: float,
        y_name: str,
        y: float,
        *,
        title: str = "",
        nearest: tuple[float, float, str] | None = None,
        value: str = "",
    ) -> None:
        parts = [f"{title}: " if title else "", f"{x_name} = {_number(x)}, {y_name} = {_number(y)}"]
        if value:
            parts.append(f" | value = {value}")
        if nearest is not None:
            near_x, near_y, label = nearest
            parts.append(f" | nearest {x_name} = {_number(near_x)}, {y_name} = {_number(near_y)}")
            if label:
                parts.append(f" ({label})")
        self.setText("".join(parts))


# ---- matplotlib -------------------------------------------------------------


def _matplotlib_nearest(axes, event) -> tuple[float, float, str] | None:
    """Closest visible line point to the cursor on screen (log axes included), or None."""
    best: tuple[float, float, float, str] | None = None
    for line in axes.get_lines():
        if not line.get_visible():
            continue
        x = np.asarray(line.get_xdata(orig=False), dtype=float)
        y = np.asarray(line.get_ydata(orig=False), dtype=float)
        if x.size == 0 or x.shape != y.shape:
            continue
        finite = np.isfinite(x) & np.isfinite(y)
        if axes.get_xscale() == "log":
            finite &= x > 0
        if axes.get_yscale() == "log":
            finite &= y > 0
        if not np.any(finite):
            continue
        x, y = x[finite], y[finite]
        screen = axes.transData.transform(np.column_stack([x, y]))
        distance = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
        index = int(np.argmin(distance))
        if distance[index] <= NEAR_PIXELS and (best is None or distance[index] < best[0]):
            label = str(line.get_label() or "")
            best = (float(distance[index]), float(x[index]), float(y[index]), "" if label.startswith("_") else label)
    return None if best is None else best[1:]


def _image_value(axes, event) -> str:
    for image in axes.get_images():  # the data image first; overlays (mask shading) are drawn later
        try:
            if not image.contains(event)[0]:
                continue
            value = image.get_cursor_data(event)
        except Exception:  # noqa: BLE001 - a readout must never break the plot
            continue
        if value is None:
            return ""
        array = np.ma.filled(np.ma.asarray(value, dtype=float), np.nan).ravel()
        if array.size == 1:
            return "masked/gap" if not np.isfinite(array[0]) else _number(float(array[0]))
        return ", ".join(_number(float(item)) for item in array)
    return ""


def attach_matplotlib(canvas, readout: CursorReadout) -> int:
    """Show the cursor position of every axes of *canvas* in *readout*; returns the connection id."""

    def moved(event) -> None:
        axes = event.inaxes
        if axes is None or event.xdata is None or event.ydata is None:
            readout.clear_position()
            return
        value = _image_value(axes, event)
        image = bool(axes.get_images())
        readout.show_position(
            _name(axes.get_xlabel(), "column" if image else "x"),
            float(event.xdata),
            _name(axes.get_ylabel(), "row" if image else "y"),
            float(event.ydata),
            title=str(axes.get_title() or ""),
            nearest=None if image else _matplotlib_nearest(axes, event),
            value=value,
        )

    canvas.mpl_connect("figure_leave_event", lambda _event: readout.clear_position())
    return canvas.mpl_connect("motion_notify_event", moved)


# ---- pyqtgraph --------------------------------------------------------------


def _plot_items(widget) -> list:
    import pyqtgraph as pg

    if isinstance(widget, pg.PlotWidget):
        return [widget.getPlotItem()]
    layout = getattr(widget, "ci", None)
    if layout is None:
        return []
    return [item for item in layout.items if isinstance(item, pg.PlotItem)]


def _log_modes(plot) -> tuple[bool, bool]:
    return bool(plot.getAxis("bottom").logMode), bool(plot.getAxis("left").logMode)


def _pyqtgraph_nearest(plot, scene_pos) -> tuple[float, float, str] | None:
    """Closest data point (curves and scatters) to the cursor in screen pixels, in view coordinates."""
    import pyqtgraph as pg

    view = plot.getViewBox()
    best: tuple[float, float, float, str] | None = None
    for item in plot.listDataItems() + [item for item in plot.items if isinstance(item, pg.ScatterPlotItem)]:
        if not item.isVisible():
            continue
        try:
            x, y = item.getData()
        except Exception:  # noqa: BLE001
            continue
        if x is None or y is None:
            continue
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.size == 0 or x.shape != y.shape:
            continue
        finite = np.isfinite(x) & np.isfinite(y)
        if not np.any(finite):
            continue
        x, y = x[finite], y[finite]
        # View -> scene is affine: map the origin and the unit steps once.
        origin = view.mapViewToScene(QtCore.QPointF(0.0, 0.0))
        unit_x = view.mapViewToScene(QtCore.QPointF(1.0, 0.0)) - origin
        unit_y = view.mapViewToScene(QtCore.QPointF(0.0, 1.0)) - origin
        screen_x = origin.x() + x * unit_x.x() + y * unit_y.x()
        screen_y = origin.y() + x * unit_x.y() + y * unit_y.y()
        distance = np.hypot(screen_x - scene_pos.x(), screen_y - scene_pos.y())
        index = int(np.argmin(distance))
        if distance[index] <= NEAR_PIXELS and (best is None or distance[index] < best[0]):
            name = item.name() if hasattr(item, "name") else ""
            best = (float(distance[index]), float(x[index]), float(y[index]), str(name or ""))
    return None if best is None else best[1:]


def attach_pyqtgraph(widget, readout: CursorReadout, *, titles: Callable[[object], str] | None = None) -> None:
    """Show the cursor position over any plot of a PlotWidget or GraphicsLayoutWidget in *readout*.

    Plots added to a layout later (dialogs that redraw) are found on each move.
    """

    def moved(scene_pos) -> None:
        for plot in _plot_items(widget):
            view = plot.getViewBox()
            if not view.sceneBoundingRect().contains(scene_pos):
                continue
            point = view.mapSceneToView(scene_pos)
            log_x, log_y = _log_modes(plot)
            x, y = point.x(), point.y()
            nearest = _pyqtgraph_nearest(plot, scene_pos)
            if nearest is not None:
                near_x, near_y, label = nearest
                nearest = (10**near_x if log_x else near_x, 10**near_y if log_y else near_y, label)
            title = titles(plot) if titles else _title(plot)
            readout.show_position(
                _name(plot.getAxis("bottom").labelText, "x"),
                10**x if log_x else x,
                _name(plot.getAxis("left").labelText, "y"),
                10**y if log_y else y,
                title=title,
                nearest=nearest,
            )
            return
        readout.clear_position()

    widget.scene().sigMouseMoved.connect(moved)
    widget._cursor_readout_slot = moved  # keep the closure alive with the widget


def _title(plot) -> str:
    label = getattr(plot, "titleLabel", None)
    if label is None or not label.isVisible():
        return ""
    return re.sub(r"<[^>]+>", "", str(label.text or "")).strip()
