"""Invariant normalization of a sample's final curves: every energy scaled to the first energy's invariant.

    Q* = integral over [q_min, q_max] of q^2 I(q) dq   (trapezoid rule on the measured points)
    I_norm(q, E) = I(q, E) * k_E,   k_E = (s_1 Q*_1) / (s_E Q*_E),   s = CF / thickness of that energy

The first energy (first measured, lowest energy index) keeps its curve; every other energy gets the same
absolute invariant s Q* as the first. The absolute scale is kept: CF and thickness still apply downstream.
When a CF is missing for any energy, s = 1 for all (the unscaled curves are matched).

Points with I <= 0 are skipped: after the subtractions they are noise or leftovers (mostly at high q),
and with the q^2 weight they can make Q* negative. The default window is q 0.003-0.15 A^-1: below
0.003 sit the beam-stop-edge points, above 0.15 the subtraction leftovers (FC_ASWAXS_Zn test, 12-19).

For the particle (excess) scattering Q* = 2 pi^2 phi (1 - phi) delta_rho^2: the amount of material
times its contrast squared. It is therefore taken from the final curve, after the solvent / Empty
and fluorescence subtractions. Normalizing before subtracting would scale sample and solvent by
different factors, and the solvent would no longer cancel.

Every energy gets its own factor. In ASAXS delta_rho^2 changes with f' near the edge, so this also
removes most of the anomalous intensity change; the normalized curves compare shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

class InvariantError(ValueError):
    """The invariant cannot be computed over the requested q window."""


@dataclass(frozen=True)
class Invariant:
    value: float
    sigma: float
    q_min: float  # q range actually used (data points inside the requested window)
    q_max: float
    points: int
    skipped: int = 0  # points in the window with I <= 0, left out of the integral


def compute_invariant(
    q: np.ndarray,
    intensity: np.ndarray,
    sigma: np.ndarray | None = None,
    q_range: Sequence[float] | None = None,
) -> Invariant:
    """Q* of one curve over ``q_range`` (None = every finite point), with its counting uncertainty.

    Points with I <= 0 are skipped (counted in ``skipped``).
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    intensity = np.asarray(intensity, dtype=float).reshape(-1)
    sigma = np.zeros_like(intensity) if sigma is None else np.asarray(sigma, dtype=float).reshape(-1)
    sigma = np.where(np.isfinite(sigma), sigma, 0.0)
    keep = np.isfinite(q) & np.isfinite(intensity)
    if q_range is not None:
        low, high = sorted(float(value) for value in q_range)
        keep &= (q >= low) & (q <= high)
    window = "the whole curve" if q_range is None else f"q {low:g}-{high:g} A^-1"
    if int(np.count_nonzero(keep)) < 2:
        raise InvariantError(f"fewer than 2 data points in {window}")
    positive = keep & (intensity > 0.0)
    skipped = int(np.count_nonzero(keep & ~positive))
    keep = positive
    if int(np.count_nonzero(keep)) < 2:
        raise InvariantError(f"fewer than 2 positive data points in {window}")
    order = np.argsort(q[keep])
    q, intensity, sigma = q[keep][order], intensity[keep][order], sigma[keep][order]
    steps = np.diff(q)
    weights = np.zeros_like(q)  # trapezoid: Q* = sum(w_i q_i^2 I_i)
    weights[:-1] += 0.5 * steps
    weights[1:] += 0.5 * steps
    value = float(np.sum(weights * q**2 * intensity))
    if not np.isfinite(value) or value <= 0.0:
        raise InvariantError(f"Q* = {value:.4g} is not positive over q {q[0]:g}-{q[-1]:g} A^-1")  # ASCII: printed to the run log / console
    error = float(np.sqrt(np.sum((weights * q**2 * sigma) ** 2)))
    return Invariant(value=value, sigma=error, q_min=float(q[0]), q_max=float(q[-1]), points=int(q.size), skipped=skipped)


def reference_factors(
    invariants: Sequence[Invariant], absolute_scales: Sequence[float | None]
) -> list[tuple[float, float]]:
    """(k, relative error of k) per curve: k = s_0 Q*_0 / (s_i Q*_i), curve 0 being the reference (first energy).

    ``absolute_scales`` are CF / thickness per curve; if any is missing or not positive, all are taken as 1.
    """
    scales = np.asarray([np.nan if value is None else float(value) for value in absolute_scales], dtype=float)
    if scales.size != len(invariants) or not np.all(np.isfinite(scales) & (scales > 0)):
        scales = np.ones(len(invariants))
    reference = invariants[0]
    reference_relative = reference.sigma / reference.value
    factors = [(1.0, 0.0)]
    for invariant, scale in zip(invariants[1:], scales[1:]):
        factor = scales[0] * reference.value / (scale * invariant.value)
        factors.append((float(factor), float(np.hypot(reference_relative, invariant.sigma / invariant.value))))
    return factors


def rescale(intensity: np.ndarray, sigma: np.ndarray, factor: float, relative_error: float) -> tuple[np.ndarray, np.ndarray]:
    """k I and its error, the uncertainty of k added in quadrature."""
    intensity = np.asarray(intensity, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return factor * intensity, factor * np.sqrt(sigma**2 + (intensity * relative_error) ** 2)


@dataclass(frozen=True)
class InvariantChoice:
    invariants: list[Invariant] | None  # one per curve (energy); None = failed
    status: str  # "ok" or "failed: ..."


def choose_invariants(
    curves: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    q_range: Sequence[float] | None,
) -> InvariantChoice:
    """Each (q, I, sigma) curve's own Q*. One failure leaves the whole sample unnormalized."""
    if not curves:
        return InvariantChoice(None, "failed: no curves")
    try:
        return InvariantChoice([compute_invariant(q, i, s, q_range) for q, i, s in curves], "ok")
    except InvariantError as exc:
        return InvariantChoice(None, f"failed: {exc}")


def read_invariant_warnings(analysis_h5: Path) -> list[str]:
    """Warnings for samples whose invariant normalization was requested but failed."""
    lines: list[str] = []
    try:
        with h5py.File(analysis_h5, "r") as handle:
            root = handle.get("/entry/asaxs_outputs")
            if not isinstance(root, h5py.Group):
                return []
            for name in sorted(root):
                metadata = root[name].get("metadata")
                if not isinstance(metadata, h5py.Group) or "invariant_status" not in metadata:
                    continue
                status = metadata["invariant_status"][()]
                status = status.decode("utf-8") if isinstance(status, bytes) else str(status)
                if status.startswith("failed"):
                    output = root[name].attrs.get("output_name", name)
                    output = output.decode("utf-8") if isinstance(output, bytes) else str(output)
                    lines.append(f"invariant normalization: {output} not normalized ({status[len('failed: '):]})")
    except OSError:
        return []
    return lines
