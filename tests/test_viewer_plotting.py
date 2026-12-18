from __future__ import annotations

import aswaxs_live.app.qt  # noqa: F401  - PySide6 before matplotlib's Qt backend
import numpy as np
from matplotlib.figure import Figure

from aswaxs_live.tools.viewer.curves import LEVEL_ANALYSIS, LEVEL_MONITOR, BackgroundSlots, ViewCurve
from aswaxs_live.tools.viewer.plotting import PlotOptions, draw_curves

Q = np.linspace(0.01, 0.5, 40)


def _curve(label: str, values, *, kind: str = "SAXS", level: str = LEVEL_MONITOR, scale: float | None = None) -> ViewCurve:
    values = np.broadcast_to(np.asarray(values, dtype=float), Q.shape).copy()
    return ViewCurve(label, Q, values, np.full(Q.size, 0.01), kind, level, 10.0, absolute_scale=scale)


def _axis():
    return Figure().add_subplot(111)


def test_plots_without_background() -> None:
    axis = _axis()
    report = draw_curves(axis, [_curve("a", 2.0), _curve("b", 3.0)], PlotOptions())
    assert report.plotted == 2
    assert [line.get_label() for line in axis.get_lines()] == ["a", "b"]
    assert axis.get_xscale() == "log" and axis.get_yscale() == "log"


def test_negative_points_hollow_markers() -> None:
    axis = _axis()
    sample = _curve("s", np.linspace(2.0, 0.5, Q.size))
    slots = BackgroundSlots(factor=1.0)
    slots.set([_curve("bg", 1.0)])
    report = draw_curves(axis, [sample], PlotOptions(), slots)
    hollow = [line for line in axis.get_lines() if line.get_markerfacecolor() == "none"]
    assert hollow and hollow[0].get_label().startswith("_s - 1 x BG")
    assert "hollow markers" in report.hidden_note
    expected = int(np.count_nonzero(np.linspace(2.0, 0.5, Q.size) - 1.0 <= 0))
    assert f"{expected} point(s)" in report.hidden_note


def test_absolute_applied_after_subtraction() -> None:
    axis = _axis()
    slots = BackgroundSlots(factor=1.0)
    slots.set([_curve("bg", 1.0)])
    draw_curves(axis, [_curve("s", 3.0, scale=2.0)], PlotOptions(absolute=True), slots)
    (line,) = axis.get_lines()
    assert np.allclose(line.get_ydata(), 4.0)


def test_absolute_without_cf_is_marked() -> None:
    axis = _axis()
    report = draw_curves(axis, [_curve("s", 3.0)], PlotOptions(absolute=True))
    (line,) = axis.get_lines()
    assert line.get_label() == "s (no CF)"
    assert report.unscaled == 1


def test_mixed_levels_note() -> None:
    slots = BackgroundSlots()
    slots.set([_curve("solvent", 0.5, level=LEVEL_ANALYSIS)])
    report = draw_curves(_axis(), [_curve("live", 2.0)], PlotOptions(), slots)
    assert "Mixed normalization" in " ".join(report.notes)


def test_fallback_background_note() -> None:
    slots = BackgroundSlots()
    slots.set([_curve("bg", 0.5, kind="SAXS")])
    report = draw_curves(_axis(), [_curve("w", 2.0, kind="WAXS")], PlotOptions(), slots)
    assert any("uses the SAXS background" in note for note in report.notes)


def test_points_for_cursor() -> None:
    report = draw_curves(_axis(), [_curve("a", 2.0)], PlotOptions())
    q, intensity, label = report.points[0]
    assert label == "a" and q.size == Q.size


def test_legend_names_the_background_bg() -> None:
    """The legend says "- 0.99 x BG"; the background bar under the plot names the background."""
    axis = _axis()
    slots = BackgroundSlots(factor=0.99)
    slots.set([_curve("solvent group average", 1.0)])
    report = draw_curves(axis, [_curve("10pEr", 3.0)], PlotOptions(), slots)
    assert [line.get_label() for line in axis.get_lines()] == ["10pEr - 0.99 x BG"]
    assert report.shown[0].label == "10pEr - 0.99 x solvent group average"  # export keeps the full name


def test_kept_subtracted_curve_is_not_subtracted_again() -> None:
    from aswaxs_live.tools.viewer.curves import subtract

    axis = _axis()
    slots = BackgroundSlots(factor=1.0)
    background = _curve("bg", 1.0)
    slots.set([background])
    kept = subtract(_curve("s", 3.0), background, 1.0)  # what Subtract & Keep puts in Processed
    report = draw_curves(axis, [kept, _curve("t", 3.0)], PlotOptions(), slots)
    assert np.allclose(report.shown[0].intensity, 2.0)  # once, not twice
    assert np.allclose(report.shown[1].intensity, 2.0)
    assert "already has its background subtracted" in report.status()
