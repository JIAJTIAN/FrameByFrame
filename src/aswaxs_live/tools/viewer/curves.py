"""Curves as the viewer handles them, whatever list they come from.

A :class:`ViewCurve` is one I(q) curve with what the viewer needs to combine it
with others safely: its kind (SAXS, WAXS or a combined/stitched curve), its
normalization level, and its integration energy. Background subtraction and
averaging work on these, so a Live frame, a curve of an analysis.h5 file and a
Processed result can be mixed in one plot.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

KINDS = ("SAXS", "WAXS", "Combined")
DETECTOR_KINDS = {"Pil300K": "SAXS", "Eig1M": "WAXS"}
LEVEL_MONITOR = "monitor"  # I / monitor: Live, frames_1d and raw-frame curves
LEVEL_ANALYSIS = "analysis"  # analysis.h5 curves: corrected further by the pipeline
LEVEL_MIXED = "mixed"
LEVEL_TEXT = {
    LEVEL_MONITOR: "Live/raw curves are I/monitor only",
    LEVEL_ANALYSIS: "analysis.h5 curves are corrected further by the pipeline",
    LEVEL_MIXED: "some curves already mix both levels",
}
DEFAULT_BACKGROUND_FACTOR = 0.99
SAME_ENERGY_KEV = 0.0005  # 0.5 eV


@dataclass(frozen=True)
class ViewCurve:
    label: str
    q: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray | None
    kind: str
    level: str
    energy_kev: float | None = None
    origin: str = ""  # "live" | "files" | "processed" | "raw"
    source_path: str = ""
    inputs: tuple[str, ...] = ()
    background_label: str = ""
    background_factor: float | None = None
    absolute_scale: float | None = None  # CF / thickness, applied when the plot asks for absolute scale
    record: object | None = None  # the H5CurveRecord of a Files curve
    # The ASWAXS-format header values (CF, thickness, xrf_bkg) the curve carries when it is no
    # longer tied to its analysis.h5 row (averages, saved Processed curves); None = unknown.
    cf: float | None = None
    thickness: float | None = None
    xrf_bkg: float | None = None

    def __eq__(self, other: object) -> bool:  # arrays make the generated __eq__ ambiguous
        return self is other

    __hash__ = object.__hash__


def kind_for_detector(detector: str) -> str:
    return DETECTOR_KINDS.get(detector, detector)


def merged_level(levels: set[str]) -> str:
    levels = {level for level in levels if level}
    if len(levels) == 1:
        return next(iter(levels))
    return LEVEL_MIXED if levels else LEVEL_MONITOR


def level_note(levels: set[str]) -> str:
    """Warning when curves of different normalization levels are combined; "" when they agree."""
    levels = {level for level in levels if level}
    if len(levels) <= 1:
        return ""
    parts = "; ".join(LEVEL_TEXT.get(level, level) for level in sorted(levels))
    return f" Mixed normalization ({parts}): treat the result as a quick look only."


class BackgroundSlots:
    """One background per curve kind; a curve uses its own kind's background."""

    def __init__(self, factor: float = DEFAULT_BACKGROUND_FACTOR) -> None:
        self.factor = float(factor)
        self.slots: dict[str, ViewCurve] = {}

    @property
    def is_empty(self) -> bool:
        return not self.slots

    def set(self, curves: list[ViewCurve]) -> None:
        """Fill the slots of the kinds in *curves* (the last curve of a kind wins); others are cleared."""
        self.slots = {}
        for curve in curves:
            self.slots[curve.kind] = curve

    def clear(self) -> None:
        self.slots = {}

    def for_curve(self, curve: ViewCurve) -> tuple[ViewCurve | None, str]:
        own = self.slots.get(curve.kind)
        if own is not None:
            return own, ""
        if not self.slots:
            return None, ""
        if len(self.slots) == 1:
            kind, background = next(iter(self.slots.items()))
            return background, f" {curve.kind} curve uses the {kind} background (no {curve.kind} background set)."
        return None, f" No {curve.kind} background set: {curve.kind} curves are shown unsubtracted."

    def label(self) -> str:
        if not self.slots:
            return "No background selected."
        names = ", ".join(f"{kind}: {self.slots[kind].label}" for kind in KINDS if kind in self.slots)
        others = ", ".join(f"{kind}: {curve.label}" for kind, curve in self.slots.items() if kind not in KINDS)
        return f"Background × {self.factor:.5g} — " + ", ".join(part for part in (names, others) if part)


def interpolate_to_q(source_q: np.ndarray, source_y: np.ndarray, target_q: np.ndarray) -> np.ndarray:
    source_q = np.asarray(source_q, dtype=float).reshape(-1)
    source_y = np.asarray(source_y, dtype=float).reshape(-1)
    target_q = np.asarray(target_q, dtype=float).reshape(-1)
    n = min(source_q.size, source_y.size)
    source_q = source_q[:n]
    source_y = source_y[:n]
    if source_q.size == target_q.size and np.allclose(source_q, target_q, rtol=1e-7, atol=1e-12, equal_nan=False):
        return source_y.copy()
    mask = np.isfinite(source_q) & np.isfinite(source_y)
    source_q = source_q[mask]
    source_y = source_y[mask]
    if source_q.size < 2:
        return np.full_like(target_q, np.nan, dtype=float)
    order = np.argsort(source_q)
    source_q = source_q[order]
    source_y = source_y[order]
    unique_q, unique_indices = np.unique(source_q, return_index=True)
    unique_y = source_y[unique_indices]
    if unique_q.size < 2:
        return np.full_like(target_q, np.nan, dtype=float)
    interpolated = np.interp(target_q, unique_q, unique_y, left=np.nan, right=np.nan)
    interpolated[~np.isfinite(target_q)] = np.nan
    return interpolated


def subtract_background_curve(
    q: np.ndarray,
    intensity: np.ndarray,
    sigma: np.ndarray | None,
    background_q: np.ndarray,
    background_intensity: np.ndarray,
    background_sigma: np.ndarray | None,
    factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    background_on_q = interpolate_to_q(background_q, background_intensity, q)
    corrected = intensity - factor * background_on_q
    corrected_sigma: np.ndarray | None = None
    if sigma is not None:
        corrected_sigma = np.asarray(sigma, dtype=float).copy()
    if background_sigma is not None:
        background_sigma_on_q = interpolate_to_q(background_q, background_sigma, q)
        if corrected_sigma is None:
            corrected_sigma = np.abs(factor) * background_sigma_on_q
        else:
            corrected_sigma = np.sqrt(corrected_sigma**2 + (factor * background_sigma_on_q) ** 2)
    return q, corrected, corrected_sigma


def subtract(curve: ViewCurve, background: ViewCurve, factor: float) -> ViewCurve:
    """*curve* − factor × *background*, the background interpolated onto the curve's q."""
    q, intensity, sigma = subtract_background_curve(
        curve.q, curve.intensity, curve.sigma, background.q, background.intensity, background.sigma, factor
    )
    return replace(
        curve,
        label=f"{curve.label} - {factor:.5g} x {background.label}",
        q=np.asarray(q, dtype=float),
        intensity=np.asarray(intensity, dtype=float),
        sigma=None if sigma is None else np.asarray(sigma, dtype=float),
        level=merged_level({curve.level, background.level}),
        inputs=(curve.label,),
        background_label=background.label,
        background_factor=float(factor),
    )


class AverageError(ValueError):
    """The selected curves cannot be averaged into one curve."""


def _same_energy(curves: list[ViewCurve]) -> None:
    energies = [(curve.label, curve.energy_kev) for curve in curves if curve.energy_kev is not None
                and np.isfinite(curve.energy_kev)]
    if not energies:
        return
    low = min(energies, key=lambda item: item[1])
    high = max(energies, key=lambda item: item[1])
    if high[1] - low[1] > SAME_ENERGY_KEV:
        raise AverageError(
            f"Cannot average curves of different energies: {low[0]} ({low[1]:.4f} keV) and "
            f"{high[0]} ({high[1]:.4f} keV)."
        )


def _same_background(curves: list[ViewCurve]) -> tuple[str, float | None]:
    """The background all *curves* already had taken off (or none); a mix cannot be averaged."""
    taken = {(curve.background_label, curve.background_factor if curve.background_label else None) for curve in curves}
    if len(taken) > 1:
        names = ", ".join(f"{curve.label} ({'minus ' + curve.background_label if curve.background_label else 'no background off'})"
                          for curve in curves)
        raise AverageError(f"Cannot average curves with different backgrounds subtracted: {names}.")
    return next(iter(taken))


def _shared(values: list[float | None]) -> float | None:
    """The one value every input has (to 1e-9 relative), else None."""
    if not values or any(value is None or not np.isfinite(value) for value in values):
        return None
    first = float(values[0])
    return first if all(np.isclose(float(value), first, rtol=1e-9, atol=0.0) for value in values) else None


def _shared_header(curves: list[ViewCurve]) -> tuple[float | None, float | None, float | None]:
    """CF, thickness and xrf_bkg shared by all *curves*; CF and thickness only together."""
    cf = _shared([curve.cf for curve in curves])
    thickness = _shared([curve.thickness for curve in curves])
    if cf is None or thickness is None or cf <= 0 or thickness <= 0:
        cf = thickness = None
    return cf, thickness, _shared([curve.xrf_bkg for curve in curves])


def header_note(curves: list[ViewCurve]) -> str:
    """Why an average of *curves* has no CF, or "" when it keeps one (or none of them had one)."""
    by_kind: dict[str, list[ViewCurve]] = {}
    for curve in curves:
        by_kind.setdefault(curve.kind, []).append(curve)
    for group in by_kind.values():
        if any(curve.cf is not None for curve in group) and _shared_header(group)[0] is None:
            return (" The averaged curves do not share one CF and thickness, so the average has none"
                    " (its ASWAXS-format export is written with CF = 1).")
    return ""


def _average_one_kind(curves: list[ViewCurve]) -> ViewCurve:
    _same_energy(curves)
    background_label, background_factor = _same_background(curves)
    lows = [float(np.nanmin(curve.q)) for curve in curves]
    highs = [float(np.nanmax(curve.q)) for curve in curves]
    low, high = max(lows), min(highs)
    if low >= high:
        names = ", ".join(curve.label for curve in curves)
        raise AverageError(f"Cannot average: the q ranges of these curves do not overlap: {names}.")
    first_q = np.asarray(curves[0].q, dtype=float)
    keep = np.isfinite(first_q) & (first_q >= low) & (first_q <= high)
    q = first_q[keep]
    stack = np.vstack([interpolate_to_q(curve.q, curve.intensity, q) for curve in curves])
    intensity = np.mean(stack, axis=0)
    sigma = None
    if all(curve.sigma is not None for curve in curves):
        errors = np.vstack([interpolate_to_q(curve.q, curve.sigma, q) for curve in curves])
        sigma = np.sqrt(np.sum(errors**2, axis=0)) / len(curves)
    energies = [curve.energy_kev for curve in curves if curve.energy_kev is not None and np.isfinite(curve.energy_kev)]
    cf, thickness, xrf_bkg = _shared_header(curves)
    first, last = curves[0], curves[-1]
    label = f"avg of {len(curves)}: {first.label}" + (f" … {last.label}" if len(curves) > 1 else "")
    return ViewCurve(
        label=label,
        q=q,
        intensity=intensity,
        sigma=sigma,
        kind=first.kind,
        level=merged_level({curve.level for curve in curves}),
        energy_kev=float(np.mean(energies)) if energies else None,
        origin="processed",
        inputs=tuple(curve.label for curve in curves),
        background_label=background_label,
        background_factor=background_factor,
        absolute_scale=None if cf is None else cf / thickness,
        cf=cf,
        thickness=thickness,
        xrf_bkg=xrf_bkg,
    )


def average(curves: list[ViewCurve]) -> list[ViewCurve]:
    """One average per curve kind, on the first curve's q grid within the common q range."""
    if not curves:
        raise AverageError("Select curves to average.")
    by_kind: dict[str, list[ViewCurve]] = {}
    for curve in curves:
        by_kind.setdefault(curve.kind, []).append(curve)
    return [_average_one_kind(group) for group in by_kind.values()]
