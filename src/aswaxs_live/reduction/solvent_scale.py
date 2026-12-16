"""Sample/solvent scale factor fitted from the data, without a solvent peak.

The sample and its solvent are measured with thicknesses and transmissions
that are not known exactly, so the solvent must be scaled before it is
subtracted::

    I_net(q) = I_sample(q) - alpha * I_solvent(q)

At high q, the particles contribute only a smooth Porod tail while the
solvent is nearly flat, so in a window (default 0.30-0.55 A^-1, the WAXS end)
the sample curve is fitted as::

    I_sample(q) = alpha * I_solvent(q) + P_e * q**-n

n depends on the system: 4 for compact particles with sharp interfaces
(Porod), 3-4 for rough/fractal surfaces, 2 for Gaussian chains, unfolded
proteins and polymer coronas, 5/3 for swollen chains; it can also be fitted.

with one alpha for all energies (the thickness does not change with energy)
and one Porod amplitude P_e per energy. The Empty curve cancels in
``I_sample - alpha * I_solvent``, so it is not needed by the fit.

The fit must use the same curves that are subtracted: stitching rescales each
group's WAXS segment onto its SAXS curve, so alpha on stitched curves differs
from alpha on WAXS-only curves by the ratio of the two groups' stitch factors.

A flat background present only in the sample (e.g. resonant Raman close to
the edge) cannot be told apart from the solvent in this window; it would make
alpha slightly too large. The per-energy values are stored so that a trend
towards the edge can be seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np


DEFAULT_Q_RANGE = (0.30, 0.55)
MIN_POINTS_PER_ENERGY = 10
# An energy whose own alpha is this far from the median of all energies' alphas is left out of the
# global fit: the thickness does not change with energy, so such an energy has a broken curve (e.g. a
# monitor glitch that scaled one group average). Both tests must fail: a relative and a robust one.
OUTLIER_RELATIVE = 0.25  # |alpha_E / median - 1|
OUTLIER_ZMAX = 5.0  # MAD modified z
MIN_ENERGIES_FOR_OUTLIERS = 3
SCALE_MODES = ("fit", "fixed")


@dataclass
class SolventScaleFit:
    alpha: float
    sigma: float
    q_range: tuple[float, float]
    energies_used: list[int] = field(default_factory=list)
    points_used: int = 0
    reduced_chi2: float = float("nan")
    per_energy: dict[int, tuple[float, float]] = field(default_factory=dict)  # energy index -> (alpha, sigma)
    exponent: float = 4.0
    exponent_fitted: bool = False
    exponent_sigma: float = 0.0
    energies_excluded: list[int] = field(default_factory=list)  # left out: own alpha far from the others

    def as_metadata(self) -> dict[str, object]:
        return {
            "solvent_scale_factor": self.alpha,
            "solvent_scale_sigma": self.sigma,
            "solvent_scale_q_range": list(self.q_range),
            "solvent_scale_energies_used": list(self.energies_used),
            "solvent_scale_energies_excluded": list(self.energies_excluded),
            "solvent_scale_points_used": int(self.points_used),
            "solvent_scale_reduced_chi2": self.reduced_chi2,
            "solvent_scale_per_energy": {str(key): list(value) for key, value in sorted(self.per_energy.items())},
            "solvent_scale_exponent": self.exponent,
            "solvent_scale_exponent_fitted": self.exponent_fitted,
            "solvent_scale_exponent_sigma": self.exponent_sigma,
            # A fitted exponent at the end of the 1-4.5 grid means the data want a steeper/flatter
            # term than allowed: check the q window (form-factor wiggles, Bragg peaks) or pick n.
            "solvent_scale_exponent_at_grid_edge": bool(
                self.exponent_fitted and self.exponent in (float(FREE_EXPONENT_GRID[0]), float(FREE_EXPONENT_GRID[-1]))
            ),
            "solvent_scale_model": f"I_sample = alpha*I_solvent + P_E*q^-{self.exponent:g}",
        }


@dataclass
class ScaleCurve:
    """One energy's sample and solvent curves on the sample's q grid."""

    energy_index: int
    q: np.ndarray
    sample: np.ndarray
    sample_sigma: np.ndarray
    solvent: np.ndarray
    solvent_sigma: np.ndarray


def _window(curve: ScaleCurve, q_range: tuple[float, float]) -> np.ndarray:
    q = np.asarray(curve.q, dtype=float)
    return (
        (q >= q_range[0])
        & (q <= q_range[1])
        & np.isfinite(curve.sample)
        & np.isfinite(curve.solvent)
        & np.isfinite(curve.sample_sigma)
        & np.isfinite(curve.solvent_sigma)
        & (curve.sample_sigma > 0)
        & (q > 0)
    )


def _solve(columns: np.ndarray, target: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    design = columns * weights[:, None]
    rhs = target * weights
    coef, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    normal = design.T @ design
    cov = np.linalg.pinv(normal)
    residual = rhs - design @ coef
    dof = max(1, design.shape[0] - design.shape[1])
    return coef, cov, float(residual @ residual / dof)


# High-q power law of the particle term, P * q**-n, by kind of system (see the README section
# "Solvent scale"): the exponent is a property of the sample, so it is a task setting.
EXPONENT_PRESETS = (
    (4.0, "4 - compact particles, sharp interface (Porod)"),
    (3.0, "3 - rough / fractal surfaces"),
    (2.0, "2 - Gaussian chains, unfolded proteins, polymer corona"),
    (5.0 / 3.0, "5/3 - swollen chains (good solvent)"),
    (0.0, "fit exponent (1-4.5, one for all energies)"),
)
FREE_EXPONENT_GRID = np.round(np.arange(1.0, 4.5001, 0.05), 4)


def _global(usable, alpha: float, exponent: float) -> tuple[float, float, float, float, int]:
    """One alpha for all energies, one power-law amplitude per energy; (alpha, sigma, chi2_red, chi2, n)."""
    for _ in range(2):  # the weights depend on alpha through the solvent error
        rows = sum(int(mask.sum()) for _curve, mask in usable)
        columns = np.zeros((rows, 1 + len(usable)))
        target = np.zeros(rows)
        weights = np.zeros(rows)
        start = 0
        for number, (curve, mask) in enumerate(usable):
            stop = start + int(mask.sum())
            q = np.asarray(curve.q, dtype=float)[mask]
            columns[start:stop, 0] = curve.solvent[mask]
            columns[start:stop, 1 + number] = q ** -exponent
            target[start:stop] = curve.sample[mask]
            weights[start:stop] = 1.0 / np.sqrt(curve.sample_sigma[mask] ** 2 + (alpha * curve.solvent_sigma[mask]) ** 2)
            start = stop
        coef, cov, chi2_red = _solve(columns, target, weights)
        alpha = float(coef[0])
    dof = max(1, rows - columns.shape[1])
    # Scale the error by sqrt(reduced chi2) when the model does not describe the data within the errors.
    sigma = float(np.sqrt(max(cov[0, 0], 0.0) * max(chi2_red, 1.0)))
    return alpha, sigma, chi2_red, chi2_red * dof, rows


def outlier_energies(per_energy: dict[int, tuple[float, float]]) -> list[int]:
    """Energies whose own alpha is far from the others' (both OUTLIER_RELATIVE and OUTLIER_ZMAX exceeded)."""
    alphas = {energy: value[0] for energy, value in per_energy.items() if np.isfinite(value[0])}
    if len(alphas) < MIN_ENERGIES_FOR_OUTLIERS:
        return []
    values = np.asarray(list(alphas.values()), dtype=float)
    median = float(np.median(values))
    if median <= 0:
        return []
    mad = float(np.median(np.abs(values - median)))
    outliers = []
    for energy, alpha in alphas.items():
        relative = abs(alpha / median - 1.0)
        robust = np.inf if mad == 0 else 0.6745 * abs(alpha - median) / mad
        if relative > OUTLIER_RELATIVE and robust > OUTLIER_ZMAX:
            outliers.append(int(energy))
    # Never leave out half or more of the energies: then there is no consensus to compare with.
    return sorted(outliers) if 2 * len(outliers) < len(alphas) else []


def _fit_usable(usable, initial_alpha: float, exponent: float):
    """(alpha, sigma, chi2_red, rows, chosen exponent, exponent sigma) of the global fit."""
    if exponent and exponent > 0:
        chosen = float(exponent)
        alpha, sigma, chi2_red, _chi2, rows = _global(usable, float(initial_alpha), chosen)
        return alpha, sigma, chi2_red, rows, chosen, 0.0
    scan = [(n, *_global(usable, float(initial_alpha), float(n))) for n in FREE_EXPONENT_GRID]
    best = min(scan, key=lambda item: item[4])
    chosen, alpha, sigma, chi2_red, best_chi2, rows = best
    # Exponents within delta-chi2 <= 1 (scaled by the reduced chi2) are equally good.
    allowed = [item for item in scan if item[4] <= best_chi2 + max(1.0, best[3])]
    spread = 0.5 * (max(item[1] for item in allowed) - min(item[1] for item in allowed))
    exponent_sigma = 0.5 * (max(item[0] for item in allowed) - min(item[0] for item in allowed))
    return alpha, float(np.hypot(sigma, spread)), chi2_red, rows, float(chosen), float(exponent_sigma)


def fit_solvent_scale(
    curves: Sequence[ScaleCurve],
    q_range: tuple[float, float] = DEFAULT_Q_RANGE,
    initial_alpha: float = 1.0,
    exponent: float = 4.0,
    exclude_outliers: bool = True,
) -> SolventScaleFit | None:
    """Global fit of one alpha (all energies) with a power-law term per energy; None without data.

    *exponent* is n of the particle term P * q**-n; 0 fits n (one value for all energies) on a grid
    from 1 to 4.5 and adds the alpha spread over the n range allowed by the data to the error.
    With *exclude_outliers*, energies whose own alpha is far from the others' are left out of the
    global fit (see ``outlier_energies``) and listed in ``energies_excluded``.
    """
    q_range = (float(min(q_range)), float(max(q_range)))
    usable = []
    for curve in curves:
        mask = _window(curve, q_range)
        if int(mask.sum()) >= MIN_POINTS_PER_ENERGY:
            usable.append((curve, mask))
    if not usable:
        return None
    alpha, sigma, chi2_red, rows, chosen, exponent_sigma = _fit_usable(usable, initial_alpha, exponent)

    def per_energy_alphas(start_alpha: float, n: float) -> dict[int, tuple[float, float]]:
        values = {}
        for curve, mask in usable:
            one_alpha, one_sigma, *_rest = _global([(curve, mask)], start_alpha, n)
            values[int(curve.energy_index)] = (one_alpha, one_sigma)
        return values

    start = alpha if np.isfinite(alpha) and alpha > 0 else float(initial_alpha)
    per_energy = per_energy_alphas(start, chosen)
    excluded = outlier_energies(per_energy) if exclude_outliers else []
    if excluded:
        kept = [(curve, mask) for curve, mask in usable if int(curve.energy_index) not in excluded]
        alpha, sigma, chi2_red, rows, chosen, exponent_sigma = _fit_usable(kept, initial_alpha, exponent)
        if np.isfinite(alpha) and alpha > 0:
            per_energy = per_energy_alphas(alpha, chosen)
        usable_fit = kept
    else:
        usable_fit = usable
    if not np.isfinite(alpha) or alpha <= 0:
        return None
    return SolventScaleFit(
        alpha=alpha,
        sigma=sigma,
        q_range=q_range,
        energies_used=[int(curve.energy_index) for curve, _mask in usable_fit],
        points_used=int(rows),
        reduced_chi2=chi2_red,
        per_energy=per_energy,
        exponent=float(chosen),
        exponent_fitted=not (exponent and exponent > 0),
        exponent_sigma=float(exponent_sigma),
        energies_excluded=excluded,
    )


# ---- one-energy estimate from raw files (Task Builder) -----------------------


@dataclass
class DetectorInput:
    detector: str
    files: list[str]  # the task's files in acquisition order (energy -> group -> frame)
    poni: str
    mask: str
    monitor_key: str


@dataclass
class SolventScaleEstimate:
    alpha: float
    sigma: float
    space: str  # "stitched SAXS+WAXS" or the single detector used
    energy_index: int
    energy_kev: float | None
    frames_per_group: int
    detector_alpha: dict[str, float] = field(default_factory=dict)  # alpha on each detector's own curves
    exponent: float = 4.0
    exponent_fitted: bool = False
    reduced_chi2: float = float("nan")
    # Sample's WAXS stitch factor / solvent's; far from 1 means the detectors disagree in the overlap.
    stitch_ratio: float | None = None
    calibration_warnings: list[str] = field(default_factory=list)  # PONI calibrated at another detector position


def sequence_files(files: Sequence[str], num_groups: int, num_frames: int, energy_index: int, group_index: int) -> list[str]:
    """Files of one group at one energy, from the acquisition-ordered file list."""
    start = ((int(energy_index) - 1) * int(num_groups) + (int(group_index) - 1)) * int(num_frames)
    return list(files[start : start + int(num_frames)])


def _group_curve(core, detector: DetectorInput, paths: list[str], npt: int, unit: str, dataset_path: str, energy_offset_ev: float):
    """Monitor-normalized mean curve of *paths* (q, I, sigma, energy) integrated like the reducer."""
    integrator = core.load_poni(str(Path(detector.poni).expanduser().resolve()))
    mask = core._load_mask(Path(detector.mask).expanduser().resolve())
    curves, sigmas, energies = [], [], []
    q_axis = None
    current_energy = None
    for path in paths:
        energy, image, monitor, _ = core.read_frame_inputs(Path(path), dataset_path, detector.monitor_key)
        if monitor is None or monitor == 0:
            raise ValueError(f"monitor {detector.monitor_key} missing or zero in {Path(path).name}")
        if energy is not None:
            energy = float(energy) + float(energy_offset_ev or 0.0) / 1000.0
            if current_energy is None or abs(energy - current_energy) > 1e-5 * abs(energy):
                integrator.wavelength = core.energy_kev_to_wavelength_m(energy)
                current_energy = energy
            energies.append(energy)
        q, intensity, sigma = core.integrate_image_with_counting_error(integrator, image, mask, npt, unit)
        if q_axis is None:
            q_axis = np.asarray(q, dtype=float)
        curves.append(np.asarray(intensity, dtype=float) / monitor)
        sigmas.append(np.asarray(sigma, dtype=float) / abs(monitor))
    stack = np.vstack(curves)
    n = stack.shape[0]
    mean = np.nanmean(stack, axis=0)
    if n > 1:  # same error model as the group averages: frame scatter / sqrt(N)
        sigma = np.nanstd(stack, axis=0, ddof=1) / np.sqrt(n)
    else:
        sigma = sigmas[0]
    energy = float(np.mean(energies)) if energies else None
    return q_axis, mean, sigma, energy


def estimate_solvent_scale(
    detectors: Sequence[DetectorInput],
    *,
    num_groups: int,
    num_frames: int,
    energy_index: int,
    sample_group: int,
    solvent_group: int,
    npt: int = 1000,
    unit: str = "q_A^-1",
    dataset_path: str = "entry/data/data",
    energy_offset_ev: float = 0.0,
    q_range: tuple[float, float] = DEFAULT_Q_RANGE,
    max_frames: int = 10,
    exponent: float = 4.0,
) -> SolventScaleEstimate:
    """Estimate alpha from one energy of the raw data, the way the final correction will see it.

    With SAXS and WAXS, each group's WAXS curve is stitched onto its SAXS
    curve as the pipeline does, and alpha is fitted on the stitched curves.
    """
    from aswaxs_live.reduction import aswaxs_sequence as core  # pylint: disable=import-outside-toplevel
    from aswaxs_live.reduction.geometry_checks import calibration_position_problem  # pylint: disable=import-outside-toplevel
    from aswaxs_live.reduction.stitching import DEFAULT_OVERLAP_Q_MAX, scale_high_q_to_low_q  # pylint: disable=import-outside-toplevel

    frames = max(1, min(int(max_frames), int(num_frames)))
    calibration_warnings = [
        problem
        for detector in detectors
        if detector.files
        and (problem := calibration_position_problem(detector.detector, detector.poni, detector.files[0]))
    ]
    curves: dict[str, dict[str, tuple]] = {}
    for detector in detectors:
        per_role = {}
        for role, group in (("sample", sample_group), ("solvent", solvent_group)):
            paths = sequence_files(detector.files, num_groups, num_frames, energy_index, group)[:frames]
            if not paths:
                raise ValueError(f"{detector.detector}: no files for group {group} at energy {energy_index}.")
            per_role[role] = _group_curve(core, detector, paths, npt, unit, dataset_path, energy_offset_ev)
        curves[detector.detector] = per_role

    def scale_curve(sample, solvent) -> ScaleCurve:
        q, s, ss, _ = sample
        qw, w, sw, _ = solvent
        return ScaleCurve(energy_index, q, s, ss, np.interp(q, qw, w), np.interp(q, qw, sw))

    detector_alpha = {}
    for name, per_role in curves.items():
        fit = fit_solvent_scale([scale_curve(per_role["sample"], per_role["solvent"])], q_range, exponent=exponent)
        if fit is not None:
            detector_alpha[name] = fit.alpha
    energy = curves[next(iter(curves))]["sample"][3]

    stitch_factors: dict[str, float] = {}
    if {"Pil300K", "Eig1M"} <= set(curves):
        stitched = {}
        for role in ("sample", "solvent"):
            low_q, low_i, low_s, _ = curves["Pil300K"][role]
            high_q, high_i, high_s, _ = curves["Eig1M"][role]
            scale, q_min, q_max, _n = scale_high_q_to_low_q(
                np.column_stack([low_q, low_i, low_s]), np.column_stack([high_q, high_i, high_s]), DEFAULT_OVERLAP_Q_MAX
            )
            stitch_factors[role] = float(scale)
            join = 0.5 * (q_min + q_max)
            keep_low, keep_high = low_q <= join, high_q > join
            q = np.concatenate([low_q[keep_low], high_q[keep_high]])
            stitched[role] = (
                q,
                np.concatenate([low_i[keep_low], high_i[keep_high] * scale]),
                np.concatenate([low_s[keep_low], high_s[keep_high] * scale]),
                energy,
            )
        fit = fit_solvent_scale([scale_curve(stitched["sample"], stitched["solvent"])], q_range, exponent=exponent)
        space = "stitched SAXS+WAXS"
    else:
        name = next(iter(curves))
        fit = fit_solvent_scale([scale_curve(curves[name]["sample"], curves[name]["solvent"])], q_range, exponent=exponent)
        space = name
    if fit is None:
        covered = ", ".join(f"{name} up to {per_role['sample'][0].max():.3f}" for name, per_role in curves.items())
        raise ValueError(
            f"The q window {q_range[0]:.2f}-{q_range[1]:.2f} A^-1 is not covered ({covered} A^-1); "
            "alpha needs the high-q end, normally the WAXS detector."
        )
    return SolventScaleEstimate(
        alpha=fit.alpha,
        sigma=fit.sigma,
        space=space,
        energy_index=int(energy_index),
        energy_kev=energy,
        frames_per_group=frames,
        detector_alpha=detector_alpha,
        exponent=fit.exponent,
        exponent_fitted=fit.exponent_fitted,
        reduced_chi2=fit.reduced_chi2,
        stitch_ratio=(
            stitch_factors["sample"] / stitch_factors["solvent"]
            if stitch_factors.get("solvent") and stitch_factors.get("sample")
            else None
        ),
        calibration_warnings=calibration_warnings,
    )
