"""Task Builder panel: how the solvent is scaled before it is subtracted.

I_net = I_sample - alpha * I_solvent. The panel sets the mode (global fit or
fixed), the particle term of the fit (P * q^-n, n by kind of system), the q
window, and estimates alpha from one energy of the raw data so the user sees
the value (and the equivalent sample thickness) before the task runs.
"""

from __future__ import annotations

import html
from typing import Callable

from aswaxs_live.app.qt import QtCore, QtWidgets, Signal, Slot
from aswaxs_live.reduction.solvent_scale import (
    DEFAULT_Q_RANGE,
    EXPONENT_PRESETS,
    DetectorInput,
    SolventScaleEstimate,
    estimate_solvent_scale,
)
from aswaxs_live.reduction.geometry_checks import stitch_ratio_problem
from aswaxs_live.workflows.task import TaskSpec


class _EstimateSignals(QtCore.QObject):
    finished = Signal(object)  # SolventScaleEstimate
    failed = Signal(str)


class _EstimateJob(QtCore.QRunnable):
    def __init__(self, kwargs: dict) -> None:
        super().__init__()
        self.kwargs = kwargs
        self.signals = _EstimateSignals()

    def run(self) -> None:
        try:
            result = estimate_solvent_scale(**self.kwargs)
        except Exception as exc:  # shown in the panel, never raised into Qt
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(result)


def estimate_inputs(task: TaskSpec, sample_group: int, solvent_group: int, energy_index: int, frames: int, q_range, exponent) -> dict:
    """Arguments of :func:`estimate_solvent_scale` for one pair of a task."""
    detectors = []
    for detector in task.active_detectors():
        files = [str(path) for path in task.detector_files(detector)]
        if not files:
            continue
        poni, mask = (task.pil300k_poni, task.pil300k_mask) if detector == "Pil300K" else (task.eig1m_poni, task.eig1m_mask)
        monitor = task.pil300k_monitor_key if detector == "Pil300K" else task.eig1m_monitor_key
        if not poni or not mask:
            raise ValueError(f"{detector}: choose its PONI and mask on the Calibration page first.")
        detectors.append(DetectorInput(detector, files, poni, mask, monitor))
    if not detectors:
        raise ValueError("Select the raw files on the Raw Data page first.")
    return {
        "detectors": detectors,
        "num_groups": int(task.num_groups),
        "num_frames": int(task.num_frames),
        "energy_index": int(energy_index),
        "sample_group": int(sample_group),
        "solvent_group": int(solvent_group),
        "npt": int(task.npt),
        "unit": str(task.unit),
        "dataset_path": str(task.dataset_path),
        "energy_offset_ev": float(task.energy_offset_ev or 0.0),
        "q_range": tuple(q_range),
        "max_frames": int(frames),
        "exponent": float(exponent),
    }


class SolventScalePanel(QtWidgets.QGroupBox):
    """Solvent-scale settings with a one-energy estimate from the raw data."""

    changed = Signal()
    estimate_ready = Signal(object)

    def __init__(
        self,
        task_provider: Callable[[], TaskSpec],
        pair_provider: Callable[[], tuple[str, int, int]],
        thickness_provider: Callable[[], float],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__("Solvent Scale", parent)
        self._task_provider = task_provider
        self._pair_provider = pair_provider
        self._thickness_provider = thickness_provider
        self._jobs: list[_EstimateJob] = []
        self.last_estimate: SolventScaleEstimate | None = None
        self.setToolTip(
            "The solvent is scaled before it is subtracted: I_net = I_sample - alpha x I_solvent.\n"
            "alpha absorbs the unmeasured sample/solvent thickness and transmission difference.\n"
            "Global fit: one alpha per sample for all energies, from the high-q window where the\n"
            "particles add only a power-law tail: I_sample = alpha x I_solvent + P x q^-n."
        )
        form = QtWidgets.QFormLayout(self)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Global fit (all energies)", "fit")
        self.mode_combo.addItem("No scaling (\u03b1 = 1)", "none")
        self.mode_combo.addItem("Fixed value", "fixed")
        self.mode_combo.addItem("From thicknesses (sample \u00f7 solvent)", "thickness")
        self.mode_combo.setToolTip(
            "Global fit: alpha is fitted for each sample over all energies when the task runs;\n"
            "the value below is used only if the fit is not possible (q window not measured).\n"
            "No scaling: the solvent is subtracted as measured (alpha = 1); nothing is fitted.\n"
            "Fixed value: the value below is subtracted as is (1 = the solvent unscaled).\n"
            "From thicknesses: alpha = Sample thickness / Solvent thickness, both entered by hand."
        )
        form.addRow("Mode", self.mode_combo)
        self.solvent_thickness_spin = QtWidgets.QDoubleSpinBox()
        self.solvent_thickness_spin.setRange(0.0001, 100.0)
        self.solvent_thickness_spin.setDecimals(4)
        self.solvent_thickness_spin.setSingleStep(0.001)
        self.solvent_thickness_spin.setValue(0.15)
        self.solvent_thickness_spin.setToolTip(
            "Path thickness of the solvent measurement, same units as Sample thickness\n"
            "(e.g. the capillary or flow-cell channel the solvent was measured in)."
        )
        form.addRow("Solvent thickness", self.solvent_thickness_spin)
        self.alpha_spin = QtWidgets.QDoubleSpinBox()
        self.alpha_spin.setRange(0.1, 10.0)
        self.alpha_spin.setDecimals(4)
        self.alpha_spin.setSingleStep(0.001)
        self.alpha_spin.setValue(1.0)
        self.alpha_spin.setToolTip("alpha: fixed value, or the fallback of the global fit. Estimate it from the data below.")
        form.addRow("alpha", self.alpha_spin)
        self.exponent_combo = QtWidgets.QComboBox()
        for value, label in EXPONENT_PRESETS:
            self.exponent_combo.addItem(label, float(value))
        self.exponent_combo.setToolTip(
            "High-q term of the particles in the fit window, P x q^-n:\n"
            "4  compact particles with a sharp interface (metal/oxide NPs, core-shell, latex) - Porod\n"
            "3  rough or fractal surfaces (aggregates, porous particles): n = 6 - Ds, between 3 and 4\n"
            "2  Gaussian chains: unfolded proteins, polymers, the corona of micelles; also thin discs\n"
            "5/3  swollen chains in a good solvent\n"
            "fit  n is fitted (one value for all energies). In a narrow window n is loosely determined\n"
            "     (it trades off against the solvent's slope); alpha's error includes that spread.\n"
            "     Prefer the preset for the system when it is known.\n"
            "No power law fits when the window holds form-factor wiggles of small particles\n"
            "(clusters ~1-3 nm, folded proteins) or Bragg peaks: move the window or use a fixed value."
        )
        form.addRow("Particle term", self.exponent_combo)
        window = QtWidgets.QHBoxLayout()
        self.q_min_spin = self._q_spin(DEFAULT_Q_RANGE[0])
        self.q_max_spin = self._q_spin(DEFAULT_Q_RANGE[1])
        window.addWidget(self.q_min_spin)
        window.addWidget(QtWidgets.QLabel("to"))
        window.addWidget(self.q_max_spin)
        window.addWidget(QtWidgets.QLabel("\u00c5\u207b\u00b9"))
        window.addStretch(1)
        form.addRow("q window", window)
        estimate_row = QtWidgets.QHBoxLayout()
        self.energy_spin = QtWidgets.QSpinBox()
        self.energy_spin.setRange(1, 999)
        self.energy_spin.setPrefix("E ")
        self.energy_spin.setToolTip("Energy used for the estimate (the run fits all energies).")
        self.frames_spin = QtWidgets.QSpinBox()
        self.frames_spin.setRange(1, 1000)
        self.frames_spin.setValue(10)
        self.frames_spin.setSuffix(" frames")
        self.frames_spin.setToolTip("Frames per group read for the estimate (more = slower, less noisy).")
        self.estimate_button = QtWidgets.QPushButton("Estimate from Data")
        self.estimate_button.setToolTip(
            "Integrate the selected pair's sample and solvent at one energy (SAXS and WAXS stitched as the\n"
            "pipeline does) and fit alpha. Uses the selected pair row, or the first pair."
        )
        self.estimate_button.clicked.connect(self.start_estimate)
        estimate_row.addWidget(self.energy_spin, 1)
        estimate_row.addWidget(self.frames_spin, 1)
        form.addRow("Estimate at", estimate_row)
        form.addRow(self.estimate_button)
        self.result_label = QtWidgets.QLabel("No estimate yet.")
        self.result_label.setWordWrap(True)
        self.result_label.setObjectName("BuilderReview")
        self.result_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(self.result_label)
        self.use_thickness_button = QtWidgets.QPushButton("Use alpha \u00d7 solvent thickness as Sample thickness")
        self.use_thickness_button.setToolTip(
            "Sets Sample thickness to the estimated alpha x Solvent thickness: the sample path equivalent\n"
            "to the solvent's, if both transmit and are monitored alike. Used for the CF/thickness scaling of the ASWAXS-format files."
        )
        self.use_thickness_button.setEnabled(False)
        form.addRow(self.use_thickness_button)
        self.sets_thickness_check = QtWidgets.QCheckBox("Run: Sample thickness = fitted alpha \u00d7 solvent thickness")
        self.sets_thickness_check.setToolTip(
            "Global fit only. When the task runs, each sample's thickness (ASWAXS-format header) becomes its fitted alpha x\n"
            "Solvent thickness instead of the Sample thickness entered (the entered value is kept in the metadata)."
        )
        form.addRow(self.sets_thickness_check)
        for widget in (self.mode_combo, self.exponent_combo):
            widget.currentIndexChanged.connect(self._emit_changed)
        for spin in (self.alpha_spin, self.q_min_spin, self.q_max_spin, self.solvent_thickness_spin):
            spin.valueChanged.connect(self._emit_changed)
        self.sets_thickness_check.toggled.connect(self._emit_changed)
        self.solvent_thickness_spin.valueChanged.connect(self.refresh_thickness_ratio)
        self.mode_combo.currentIndexChanged.connect(self._update_mode)
        # Mode "none" shows alpha locked at 1; the value typed before is kept and comes back on leaving it.
        self._previous_mode: object = None
        self._kept_alpha: float | None = None
        self._update_mode()

    @staticmethod
    def _q_spin(value: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(0.001, 10.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.01)
        spin.setValue(value)
        spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setMinimumWidth(64)
        return spin

    def _emit_changed(self, *_args) -> None:
        self.changed.emit()

    def _update_mode(self, *_args) -> None:
        mode = self.mode_combo.currentData()
        fit = mode == "fit"
        if mode == "none" and self._previous_mode != "none":
            self._kept_alpha = float(self.alpha_spin.value())
            self.alpha_spin.setValue(1.0)
        elif mode != "none" and self._previous_mode == "none" and self._kept_alpha is not None:
            self.alpha_spin.setValue(self._kept_alpha)
        self._previous_mode = mode
        self.alpha_spin.setPrefix("fallback " if fit else "")
        self.alpha_spin.setReadOnly(mode == "thickness")
        self.alpha_spin.setEnabled(mode != "none")
        self.sets_thickness_check.setEnabled(fit)
        for widget in (self.exponent_combo, self.q_min_spin, self.q_max_spin):
            widget.setEnabled(mode not in ("thickness", "none"))
        self.refresh_thickness_ratio()

    @Slot()
    def refresh_thickness_ratio(self, *_args) -> None:
        """Mode "thickness": alpha shows Sample thickness / Solvent thickness."""
        if self.mode_combo.currentData() == "thickness":
            self.alpha_spin.setValue(float(self._thickness_provider()) / float(self.solvent_thickness_spin.value()))

    # ---- settings -----------------------------------------------------------

    def settings(self) -> dict[str, object]:
        return {
            "solvent_scale_mode": str(self.mode_combo.currentData()),
            "solvent_scale": float(
                self._kept_alpha if self.mode_combo.currentData() == "none" and self._kept_alpha is not None else self.alpha_spin.value()
            ),
            "solvent_scale_q_min": float(min(self.q_min_spin.value(), self.q_max_spin.value())),
            "solvent_scale_q_max": float(max(self.q_min_spin.value(), self.q_max_spin.value())),
            "solvent_scale_exponent": float(self.exponent_combo.currentData()),
            "solvent_thickness": float(self.solvent_thickness_spin.value()),
            "solvent_scale_sets_thickness": bool(self.sets_thickness_check.isChecked()),
        }

    def set_settings(self, values: dict) -> None:
        mode = str(values.get("solvent_scale_mode", "fit"))
        self._previous_mode = None  # the loaded alpha is the value to keep if the mode is "none"
        self.alpha_spin.setValue(float(values.get("solvent_scale", 1.0) or 1.0))
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(mode)))
        self.q_min_spin.setValue(float(values.get("solvent_scale_q_min", DEFAULT_Q_RANGE[0])))
        self.q_max_spin.setValue(float(values.get("solvent_scale_q_max", DEFAULT_Q_RANGE[1])))
        exponent = float(values.get("solvent_scale_exponent", 4.0))
        index = next(
            (number for number in range(self.exponent_combo.count()) if abs(float(self.exponent_combo.itemData(number)) - exponent) < 1e-6),
            0,
        )
        self.exponent_combo.setCurrentIndex(index)
        self.solvent_thickness_spin.setValue(float(values.get("solvent_thickness", self._thickness_provider()) or 0.15))
        self.sets_thickness_check.setChecked(bool(values.get("solvent_scale_sets_thickness", False)))
        self._update_mode()

    def set_energy_count(self, count: int) -> None:
        self.energy_spin.setMaximum(max(1, int(count)))

    # ---- estimate -------------------------------------------------------------

    @Slot()
    def start_estimate(self, *, background: bool = True) -> None:
        try:
            name, sample_group, solvent_group = self._pair_provider()
            task = self._task_provider()
            settings = self.settings()
            kwargs = estimate_inputs(
                task,
                sample_group,
                solvent_group,
                self.energy_spin.value(),
                self.frames_spin.value(),
                (settings["solvent_scale_q_min"], settings["solvent_scale_q_max"]),
                settings["solvent_scale_exponent"],
            )
        except Exception as exc:
            self.show_error(str(exc))
            return
        self._pair_name = name
        self.estimate_button.setEnabled(False)
        self.result_label.setText(
            f"Estimating alpha for '{name}' (sample group {sample_group}, solvent group {solvent_group}) "
            f"at energy {self.energy_spin.value()}…"
        )
        job = _EstimateJob(kwargs)
        job.signals.finished.connect(self.show_estimate)
        job.signals.failed.connect(self.show_error)
        if not background:
            job.run()
            return
        job.setAutoDelete(False)
        self._jobs.append(job)
        job.signals.finished.connect(lambda *_a, done=job: self._jobs.remove(done) if done in self._jobs else None)
        job.signals.failed.connect(lambda *_a, done=job: self._jobs.remove(done) if done in self._jobs else None)
        QtCore.QThreadPool.globalInstance().start(job)

    @Slot(object)
    def show_estimate(self, estimate: SolventScaleEstimate) -> None:
        self.last_estimate = estimate
        self.estimate_button.setEnabled(True)
        if self.mode_combo.currentData() == "none":
            self._kept_alpha = round(estimate.alpha, 4)  # shown below; alpha stays 1 in this mode
        elif self.mode_combo.currentData() != "thickness":
            self.alpha_spin.setValue(round(estimate.alpha, 4))
        thickness = float(self.solvent_thickness_spin.value())
        energy = f" ({estimate.energy_kev:.4f} keV)" if estimate.energy_kev else ""
        term = f"q^-{estimate.exponent:g}" + (" (fitted)" if estimate.exponent_fitted else "")
        others = ", ".join(f"{name} alone {value:.4f}" for name, value in estimate.detector_alpha.items())
        lines = [
            f"<b>alpha = {estimate.alpha:.4f} \u00b1 {estimate.sigma:.4f}</b> for '{getattr(self, '_pair_name', '')}', "
            f"energy {estimate.energy_index}{energy}, {estimate.frames_per_group} frames/group, {estimate.space}, "
            f"particle term {term}.",
            f"Suggested sample thickness: alpha \u00d7 solvent thickness {thickness:g} = <b>{estimate.alpha * thickness:.4g}</b> "
            "(same units; if sample and solvent transmit and are monitored alike).",
        ]
        if others and estimate.space.startswith("stitched"):
            lines.append(
                f"On each detector's own curves: {others}. The stitched value is the one the correction uses: "
                "stitching rescales each group's WAXS onto its SAXS."
            )
        stitch_problem = (
            stitch_ratio_problem(getattr(self, "_pair_name", "") or "This sample", estimate.stitch_ratio)
            if estimate.stitch_ratio is not None
            else None
        )
        for problem in estimate.calibration_warnings:
            lines.append(f"<span style='color:#b00020'><b>Warning:</b> {html.escape(problem, quote=False)}</span>")
        if stitch_problem:
            lines.append(f"<span style='color:#b00020'><b>Warning:</b> {html.escape(stitch_problem, quote=False)}</span>")
        elif estimate.alpha < 0.95 or estimate.alpha > 1.05:
            lines.append("alpha differs from 1 by more than 5%: check the pair's groups, bubbles or the cell position.")
        self.result_label.setText("<br>".join(lines))
        self.use_thickness_button.setEnabled(True)
        self.estimate_ready.emit(estimate)

    @Slot(str)
    def show_error(self, message: str) -> None:
        self.estimate_button.setEnabled(True)
        self.result_label.setText(f"Cannot estimate alpha: {message}")
