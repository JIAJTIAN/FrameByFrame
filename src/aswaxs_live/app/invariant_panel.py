"""Task Builder panel: invariant normalization of the final sample curves (see reduction/invariant.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping

from aswaxs_live.app.qt import QtWidgets, Signal

_ENABLE_TIP = (
    "Scale each energy of the sample's final curve to the scattering invariant of the first energy:\n"
    "    Q* = ∫ q² I(q) dq   (trapezoid rule over the measured points),\n"
    "    I_norm(E) = I(E) · Q*(first energy) / Q*(E)   on the absolute scale (CF / thickness of each energy).\n"
    "The first energy keeps its curve; the absolute scale is kept, the CF and thickness still apply.\n"
    "For the particle signal Q* = 2π² φ(1−φ) Δρ²: amount of material × contrast².\n"
    "Use it to compare curve shapes of samples with different concentrations.\n"
    "Points with I \u2264 0 (negative after the subtraction) are skipped in the integral.\n\n"
    "Every energy gets its own factor. Q* \u221d contrast\u00b2, which changes with f\u2032 near the\n"
    "edge, so the anomalous intensity change between energies is removed as well: the normalized\n"
    "curves all have the first energy's Q* and show how the shape changes with energy.\n\n"
    "It is the last step, after the solvent/Empty and fluorescence subtraction:\n"
    "• before subtracting, Q* would mostly measure the solvent and the cell, not the particles;\n"
    "• sample and solvent would be scaled by different factors, so the solvent would no longer cancel;\n"
    "• a constant fluorescence level c adds c(q_max³ − q_min³)/3 to Q*.\n\n"
    "The factor of each energy is stored as invariant_scale; its ASWAXS-format files keep the GC CF and thickness.\n"
    "The solvent, Empty and Air reference curves are not normalized.\n"
    "Changing it on a finished task needs Redo Analysis."
)
_WHOLE_TIP = (
    "Use every measured point with I > 0 of the sample's final curve (stitched SAXS+WAXS when both are used).\n"
    "The q² weight makes the high-q end count most: a 1 % leftover of the water peak near\n"
    "2 Å⁻¹ can outweigh the particle signal; the default 0.003–0.15 Å⁻¹ window avoids that."
)
_RANGE_TIP = (
    "q window (Å⁻¹) of the invariant integral ∫ q² I(q) dq, clipped to the measured points.\n"
    "Default 0.003–0.15: below 0.003 sit the beam-stop-edge points, above 0.15 the subtraction leftovers.\n"
    "Pick it where q²I has its peak and has fallen back near zero (Kratky Preview).\n"
    "Only used when “Whole q range” is not ticked. If the window holds fewer than 2 points or Q* ≤ 0,\n"
    "the sample is left unnormalized and the task shows a warning."
)


_KRATKY_TIP = (
    "Plot q² I of this task's final sample curves (one per energy, before the normalization)\n"
    "with the Q* window shaded; drag the window and press “Use This q Range”.\n"
    "Needs a finished run of the task (or open another analysis file there)."
)


class InvariantPanel(QtWidgets.QGroupBox):
    """Invariant normalization on/off and its q range (0.003-0.15 by default)."""

    changed = Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Invariant Normalization", parent)
        self.setToolTip(_ENABLE_TIP)
        form = QtWidgets.QFormLayout(self)
        self.enable_check = QtWidgets.QCheckBox("Scale energies to the first energy's Q*")
        self.enable_check.setToolTip(_ENABLE_TIP)
        form.addRow(self.enable_check)
        self.whole_q_check = QtWidgets.QCheckBox("Whole q range")
        self.whole_q_check.setChecked(False)
        self.whole_q_check.setToolTip(_WHOLE_TIP)
        form.addRow(self.whole_q_check)
        self.q_min_spin = self._q_spin(0.003)
        self.q_max_spin = self._q_spin(0.15)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.q_min_spin)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.q_max_spin)
        row.addWidget(QtWidgets.QLabel("Å⁻¹"))
        row.addStretch(1)
        range_label = QtWidgets.QLabel("q range")
        range_label.setToolTip(_RANGE_TIP)
        form.addRow(range_label, row)
        self.kratky_button = QtWidgets.QPushButton("Kratky Preview…")
        self.kratky_button.setToolTip(_KRATKY_TIP)
        self.kratky_button.clicked.connect(lambda _checked=False: self.open_kratky_preview())
        form.addRow(self.kratky_button)
        # The analysis.h5 whose curves the preview shows; the Dashboard points it at the builder task.
        self.analysis_source: Callable[[], Path | None] = lambda: None
        # The widget signals carry a value; changed() carries none, so emit through a lambda.
        for check in (self.enable_check, self.whole_q_check):
            check.toggled.connect(lambda _checked: self._refresh())
            check.toggled.connect(lambda _checked: self.changed.emit())
        for spin in (self.q_min_spin, self.q_max_spin):
            spin.valueChanged.connect(lambda _value: self.changed.emit())
        self._refresh()

    @staticmethod
    def _q_spin(value: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(0.0, 10.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.001)
        spin.setValue(value)
        spin.setToolTip(_RANGE_TIP)
        return spin

    def open_kratky_preview(self):
        """Open the Kratky preview (non-blocking); its accepted window becomes this panel's q range."""
        from aswaxs_live.app.kratky_preview import KratkyPreviewDialog, apply_range  # pyqtgraph only when used

        dialog = KratkyPreviewDialog(self.analysis_source(), (self.q_min_spin.value(), self.q_max_spin.value()), self.window())
        dialog.accepted.connect(lambda: self.set_settings(apply_range(self.settings(), dialog.selected_range())))
        dialog.open()
        return dialog

    def _refresh(self) -> None:
        enabled = self.enable_check.isChecked()
        custom = enabled and not self.whole_q_check.isChecked()
        self.whole_q_check.setEnabled(enabled)
        self.q_min_spin.setEnabled(custom)
        self.q_max_spin.setEnabled(custom)

    def settings(self) -> dict[str, object]:
        """TaskSpec fields (see TaskSpec.invariant_settings for what the reducer receives)."""
        low, high = sorted((self.q_min_spin.value(), self.q_max_spin.value()))
        return {
            "invariant_normalization": self.enable_check.isChecked(),
            "invariant_whole_q": self.whole_q_check.isChecked(),
            "invariant_q_min": low,
            "invariant_q_max": high,
        }

    def set_settings(self, values: Mapping[str, object]) -> None:
        self.enable_check.setChecked(bool(values.get("invariant_normalization", False)))
        self.whole_q_check.setChecked(bool(values.get("invariant_whole_q", False)))
        self.q_min_spin.setValue(float(values.get("invariant_q_min", 0.003) or 0.0))
        self.q_max_spin.setValue(float(values.get("invariant_q_max", 0.15) or 0.0))
        self._refresh()
