"""Kratky preview (q² I vs q) for choosing the q window of the invariant Q* (see reduction/invariant.py).

It shows the sample's final curves of a finished task, before the invariant normalization, one
per energy. Q* = ∫ q² I dq is the area under these curves, so a good window contains the whole
peak and ends where q² I has fallen back near zero, before the noisy, partly negative high-q end.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np
import pyqtgraph as pg

from aswaxs_live.app.cursor_readout import CursorReadout, attach_pyqtgraph
from aswaxs_live.app.qt import QtWidgets

_HELP = (
    "q² I of the sample's final curves (after the background and fluorescence subtraction, before the\n"
    "invariant normalization), one curve per energy, colour from low (dark) to high energy (yellow).\n"
    "Q* is the area under these curves inside the shaded window; points with I ≤ 0 are skipped.\n"
    "Choose the window so it holds the whole peak and ends where q² I has fallen back near zero:\n"
    "• starting too low takes in the beam-stop-edge points;\n"
    "• ending too high adds the noisy, partly negative leftovers of the subtraction, weighted by q²."
)
_NO_FILE = (
    "No analysis file with ASAXS outputs yet. Run the task once (invariant normalization on or off),\n"
    "or open an analysis file of the same sample."
)


SKIPPED_WARNING_PERCENT = 5.0  # whole q range on FC_ASWAXS_Zn: 23.5 % of the points are <= 0


@dataclass(frozen=True)
class KratkyCurves:
    """Final curves of one ASAXS output: rows = energies (NaN padded)."""

    q: np.ndarray
    intensity: np.ndarray
    energy: np.ndarray


def read_kratky_curves(analysis_h5: Path) -> dict[str, KratkyCurves]:
    """Per ASAXS output, the final curves before the invariant normalization (its factor divided out)."""
    curves: dict[str, KratkyCurves] = {}
    with h5py.File(analysis_h5, "r") as handle:
        outputs = handle.get("entry/asaxs_outputs")
        if outputs is None:
            return curves
        for name in outputs:
            data = outputs[name].get("corrected_I_q_E")
            if data is None or "q" not in data or "I" not in data:
                continue
            q = np.atleast_2d(np.asarray(data["q"][()], dtype=float))
            intensity = np.atleast_2d(np.asarray(data["I"][()], dtype=float))
            if "invariant_scale" in data:
                scale = np.asarray(data["invariant_scale"][()], dtype=float).reshape(-1)
                intensity = intensity / np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)[:, None]
            energy = np.asarray(data["energy"][()], dtype=float).reshape(-1) if "energy" in data else np.arange(len(q), dtype=float)
            curves[str(name)] = KratkyCurves(q=q, intensity=intensity, energy=energy)
    return curves


def window_summary(q: np.ndarray, rows: np.ndarray, q_range: Sequence[float]) -> dict[str, float]:
    """Points used and skipped (I ≤ 0) in the window over all curves, and q² I at the window end in %
    of its peak (median over the curves): near 0 means the window holds the whole Q* area."""
    rows = np.atleast_2d(np.asarray(rows, dtype=float))
    q = np.broadcast_to(np.asarray(q, dtype=float), rows.shape)
    low, high = sorted(float(value) for value in q_range)
    used = skipped = 0
    tails = []
    for q_row, row in zip(q, rows):
        finite = np.isfinite(q_row) & np.isfinite(row)
        inside = finite & (q_row >= low) & (q_row <= high)
        positive = inside & (row > 0)
        used += int(np.count_nonzero(positive))
        skipped += int(np.count_nonzero(inside & ~positive))
        kratky = q_row**2 * row
        peak = np.nanmax(np.where(finite & (row > 0), kratky, np.nan)) if np.any(finite & (row > 0)) else np.nan
        if np.count_nonzero(positive) and np.isfinite(peak) and peak > 0:
            order = np.argsort(q_row[positive])
            tails.append(float(np.mean(kratky[positive][order][-3:]) / peak * 100.0))
    return {
        "points": float(used),
        "skipped": float(skipped),
        "tail_percent": float(np.median(tails)) if tails else float("nan"),
    }


class KratkyPreviewDialog(QtWidgets.QDialog):
    """q² I of every energy with a draggable q window; accept() keeps the window."""

    def __init__(
        self,
        analysis_h5: Path | None,
        q_range: Sequence[float],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kratky Preview: q range of the invariant Q*")
        self.resize(860, 600)
        self.curves: dict[str, KratkyCurves] = {}
        self.curve_items: list[pg.PlotDataItem] = []
        self._syncing = False
        layout = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Sample"))
        self.output_combo = QtWidgets.QComboBox()
        self.output_combo.currentIndexChanged.connect(lambda _index: self._draw())
        top.addWidget(self.output_combo, 1)
        open_button = QtWidgets.QPushButton("Open Analysis File…")
        open_button.setToolTip("Preview the curves of another analysis.h5 (e.g. an earlier run of the same sample).")
        open_button.clicked.connect(self._browse)
        top.addWidget(open_button)
        layout.addLayout(top)

        self.plot = pg.PlotWidget(background="w")
        self.plot.setLogMode(x=True, y=False)
        self.plot.setLabel("bottom", "q (Å⁻¹)")
        self.plot.setLabel("left", "q² I")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setToolTip(_HELP)
        self.plot.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#6b7280", width=1)))
        low, high = sorted(float(value) for value in q_range)
        self.region = pg.LinearRegionItem(values=(np.log10(max(low, 1e-6)), np.log10(max(high, 1e-6))), brush=(59, 130, 246, 40))
        self.region.setZValue(10)
        self.region.sigRegionChanged.connect(self._region_moved)
        self.plot.addItem(self.region)
        layout.addWidget(self.plot, 1)
        self.cursor_readout = CursorReadout()
        attach_pyqtgraph(self.plot, self.cursor_readout)
        layout.addWidget(self.cursor_readout)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("q window"))
        self.q_min_spin = self._spin(low)
        self.q_max_spin = self._spin(high)
        row.addWidget(self.q_min_spin)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.q_max_spin)
        row.addWidget(QtWidgets.QLabel("Å⁻¹"))
        row.addStretch(1)
        layout.addLayout(row)
        for spin in (self.q_min_spin, self.q_max_spin):
            spin.valueChanged.connect(lambda _value: self._spins_changed())

        self.summary_label = QtWidgets.QLabel()
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        help_label = QtWidgets.QLabel(_HELP)
        help_label.setStyleSheet("color: #4b5563;")
        layout.addWidget(help_label)

        buttons = QtWidgets.QDialogButtonBox()
        apply_button = buttons.addButton("Use This q Range", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        apply_button.setToolTip("Copy the window to the task's Invariant Normalization q range.")
        buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.load(analysis_h5)

    @staticmethod
    def _spin(value: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(0.0, 10.0)
        spin.setDecimals(4)
        spin.setSingleStep(0.001)
        spin.setValue(value)
        return spin

    def selected_range(self) -> tuple[float, float]:
        low, high = sorted((self.q_min_spin.value(), self.q_max_spin.value()))
        return low, high

    def load(self, analysis_h5: Path | None) -> None:
        self.curves = {}
        if analysis_h5 is not None and Path(analysis_h5).is_file():
            try:
                self.curves = read_kratky_curves(Path(analysis_h5))
            except (OSError, KeyError, ValueError):
                self.curves = {}
        self.output_combo.blockSignals(True)
        self.output_combo.clear()
        self.output_combo.addItems(list(self.curves))
        self.output_combo.blockSignals(False)
        if analysis_h5 is not None:
            self.setWindowTitle(f"Kratky Preview: q range of the invariant Q* — {Path(analysis_h5).name}")
        self._draw()

    def _browse(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open analysis file", "", "Analysis HDF5 (*_analysis.h5 *.h5)")
        if path:
            self.load(Path(path))

    def _current(self) -> KratkyCurves | None:
        return self.curves.get(self.output_combo.currentText())

    def _draw(self) -> None:
        for item in self.curve_items:
            self.plot.removeItem(item)
        self.curve_items = []
        data = self._current()
        if data is None:
            self.summary_label.setText(_NO_FILE)
            return
        order = np.argsort(data.energy)
        colours = pg.colormap.get("viridis").map(np.linspace(0.0, 1.0, max(len(order), 2)), mode="qcolor")
        peaks = []
        for rank, index in enumerate(order):
            q, intensity = data.q[index], data.intensity[index]
            keep = np.isfinite(q) & np.isfinite(intensity) & (q > 0)
            kratky = q[keep] ** 2 * intensity[keep]
            if kratky.size:
                peaks.append(np.nanmax(kratky))
            item = self.plot.plot(q[keep], kratky, pen=pg.mkPen(colours[rank], width=1), name=f"{data.energy[index]:.4f} keV")
            self.curve_items.append(item)
        if peaks and np.isfinite(np.max(peaks)) and np.max(peaks) > 0:
            self.plot.setYRange(-0.15 * max(peaks), 1.1 * max(peaks), padding=0)
        self._update_summary()

    def _region_moved(self) -> None:
        if self._syncing:
            return
        low, high = self.region.getRegion()
        self._syncing = True
        self.q_min_spin.setValue(10**low)
        self.q_max_spin.setValue(10**high)
        self._syncing = False
        self._update_summary()

    def _spins_changed(self) -> None:
        if self._syncing:
            return
        low, high = self.selected_range()
        self._syncing = True
        self.region.setRegion((np.log10(max(low, 1e-6)), np.log10(max(high, 1e-6))))
        self._syncing = False
        self._update_summary()

    def _update_summary(self) -> None:
        data = self._current()
        if data is None:
            self.summary_label.setText(_NO_FILE)
            return
        low, high = self.selected_range()
        summary = window_summary(data.q, data.intensity, (low, high))
        total = summary["points"] + summary["skipped"]
        share = summary["skipped"] / total * 100.0 if total else 0.0
        text = (
            f"q {low:.4g}–{high:.4g} Å⁻¹ over {len(data.energy)} energies: {int(summary['points'])} points used, "
            f"{int(summary['skipped'])} with I ≤ 0 skipped ({share:.1f} %). "
            f"q² I at the window end = {summary['tail_percent']:.1f} % of its peak (median); "
            "keep it below a few %: larger means the window cuts off part of Q*."
        )
        if share > SKIPPED_WARNING_PERCENT:
            text += (
                f"\nMore than {SKIPPED_WARNING_PERCENT:g} % of the points are ≤ 0: the window reaches into the subtraction "
                "leftovers, and the positive noise there still adds to Q*. End the window lower."
            )
        self.summary_label.setText(text)


def apply_range(values: Mapping[str, object], q_range: Sequence[float]) -> dict[str, object]:
    """Invariant settings with the preview's window (and 'Whole q range' off)."""
    low, high = sorted(float(value) for value in q_range)
    return {**values, "invariant_whole_q": False, "invariant_q_min": low, "invariant_q_max": high}
