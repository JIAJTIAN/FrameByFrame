"""Draw ViewCurves on one I(q) axis, with the background slots applied."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from aswaxs_live.tools.iq_viewer.viewer import (
    IQ_ABSOLUTE_Y_LABEL,
    IQ_Y_LABEL,
    MAX_ERROR_BAR_POINTS,
    H5CurveRecord,
    _apply_iq_axes_style,
    _background_already_subtracted,
    _HiddenPoints,
    _plot_mask,
    _publication_color,
    _subtracted_twice_note,
)
from aswaxs_live.tools.viewer.curves import BackgroundSlots, ViewCurve, level_note, subtract

MIXED_ABSOLUTE_Y_LABEL = r"$I(q)\times CF/t$ (cm$^{-1}$); (no CF): a.u."


@dataclass
class PlotOptions:
    log_q: bool = True
    log_i: bool = True
    errors: bool = False
    legend: bool = True
    absolute: bool = False


@dataclass
class PlotReport:
    plotted: int = 0
    unscaled: int = 0
    hidden_note: str = ""
    notes: list[str] = field(default_factory=list)
    points: list[tuple[np.ndarray, np.ndarray, str]] = field(default_factory=list)
    shown: list[ViewCurve] = field(default_factory=list)  # the curves as drawn (subtracted, scaled)

    def status(self) -> str:
        return f"{self.hidden_note}{''.join(self.notes)}"


def prepared_curves(
    curves: list[ViewCurve], backgrounds: BackgroundSlots | None, absolute: bool = False
) -> tuple[list[ViewCurve], list[str], int]:
    """The curves as they are shown: background subtracted, then absolute-scaled; plus notes."""
    notes: list[str] = []
    shown: list[ViewCurve] = []
    unscaled = 0
    levels: set[str] = set()
    twice: list[str] = []
    kept = 0
    for curve in curves:
        levels.add(curve.level)
        result = curve
        if curve.background_label and backgrounds is not None and not backgrounds.is_empty:
            kept += 1  # a Subtract & Keep curve: its background is already off, never take it twice
        elif backgrounds is not None and not backgrounds.is_empty:
            background, note = backgrounds.for_curve(curve)
            if note and note not in notes:
                notes.append(note)
            if background is not None:
                levels.add(background.level)
                if isinstance(curve.record, H5CurveRecord) and _background_already_subtracted(curve.record):
                    twice.append(curve.label)
                result = subtract(curve, background, backgrounds.factor)
        if absolute:
            if curve.absolute_scale is None:
                unscaled += 1
                result = replace(result, label=f"{result.label} (no CF)")
            else:
                scale = float(curve.absolute_scale)
                result = replace(
                    result,
                    intensity=result.intensity * scale,
                    sigma=None if result.sigma is None else result.sigma * scale,
                )
        shown.append(result)
    if unscaled:
        notes.append(f" Absolute scale: {unscaled} without a CF, shown unscaled and marked (no CF).")
    if kept:
        notes.append(f" Not subtracted again: {kept} Processed curve(s) already has its background subtracted.")
    mixed = level_note(levels)
    if mixed:
        notes.append(mixed)
    twice_note = _subtracted_twice_note(twice)
    if twice_note:
        notes.append(twice_note)
    return shown, notes, unscaled


def _error_bars(axis: Any, q: np.ndarray, intensity: np.ndarray, sigma: np.ndarray, mask: np.ndarray, color) -> None:
    sigma = np.asarray(sigma, dtype=float)
    sigma_mask = mask & np.isfinite(sigma) & (sigma >= 0)
    if np.count_nonzero(sigma_mask) < 2:
        return
    x, y, err = q[sigma_mask], intensity[sigma_mask], sigma[sigma_mask]
    if x.size > MAX_ERROR_BAR_POINTS:
        indices = np.linspace(0, x.size - 1, MAX_ERROR_BAR_POINTS).astype(int)
        x, y, err = x[indices], y[indices], err[indices]
    axis.errorbar(x, y, yerr=err, fmt="none", ecolor=color, alpha=0.35, linewidth=0.7, capsize=0)


def _legend_label(original: ViewCurve, shown: ViewCurve, factor: float) -> str:
    """Short legend text: a background taken off in this plot is "BG" (the bar under the plot names it)."""
    if shown.background_label and not original.background_label:
        label = f"{original.label} - {factor:.5g} x BG"
        return f"{label} (no CF)" if shown.label.endswith(" (no CF)") else label
    return shown.label


def _draw_one(axis: Any, curve: ViewCurve, label: str, color, options: PlotOptions, hidden: _HiddenPoints | None,
              points: list) -> bool:
    q = np.asarray(curve.q, dtype=float)
    intensity = np.asarray(curve.intensity, dtype=float)
    mask = _plot_mask(q, intensity, options.log_q, options.log_i)
    negative = np.zeros_like(mask)
    if hidden is not None and options.log_i:
        shown_q = np.isfinite(q) & (q > 0 if options.log_q else True)
        not_positive = shown_q & np.isfinite(intensity) & (intensity <= 0)
        negative = not_positive & (intensity < 0)
        hidden.add(q[not_positive])
    if np.count_nonzero(mask) < 2 and np.count_nonzero(negative) < 2:
        return False
    if np.count_nonzero(mask) >= 2:
        axis.plot(q[mask], intensity[mask], linewidth=1.4, color=color, label=label)
        points.append((q[mask], intensity[mask], label))
        if options.errors and curve.sigma is not None:
            _error_bars(axis, q, intensity, curve.sigma, mask, color)
    if np.any(negative):
        magnitude = np.abs(intensity[negative])
        axis.plot(
            q[negative], magnitude, linestyle="none", marker="o", markersize=3.0,
            markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.8,
            label=f"_{label} (I < 0)",  # leading underscore: kept out of the legend
        )
        points.append((q[negative], magnitude, f"{label} (I < 0, |I| shown)"))
    return True


def draw_curves(
    axis: Any,
    curves: list[ViewCurve],
    options: PlotOptions,
    backgrounds: BackgroundSlots | None = None,
) -> PlotReport:
    """Clear *axis* and draw *curves* (background subtracted when *backgrounds* has any)."""
    axis.clear()
    report = PlotReport()
    shown, report.notes, report.unscaled = prepared_curves(curves, backgrounds, options.absolute)
    subtracting = backgrounds is not None and not backgrounds.is_empty
    hidden = _HiddenPoints() if subtracting else None
    factor = backgrounds.factor if backgrounds is not None else 1.0
    for number, (original, curve) in enumerate(zip(curves, shown)):
        color = _publication_color(number, max(1, len(shown)))
        if _draw_one(axis, curve, _legend_label(original, curve, factor), color, options, hidden, report.points):
            report.plotted += 1
            report.shown.append(curve)
    axis.set_xscale("log" if options.log_q else "linear")
    axis.set_yscale("log" if options.log_i else "linear")
    _apply_iq_axes_style(axis)
    if options.absolute and not report.unscaled and curves:
        axis.set_ylabel(IQ_ABSOLUTE_Y_LABEL)
    elif options.absolute:
        axis.set_ylabel(MIXED_ABSOLUTE_Y_LABEL)
    else:
        axis.set_ylabel(IQ_Y_LABEL)
    if options.legend and report.plotted and report.plotted <= 30:
        legend = axis.legend(fontsize=7, loc="best")
        legend.set_draggable(True)
    report.hidden_note = hidden.note() if hidden is not None else ""
    return report
