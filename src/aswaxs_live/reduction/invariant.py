"""Invariant normalization of a sample's final curve: I_norm(q) = I(q) / Q*.

    Q* = integral over [q_min, q_max] of q^2 I(q) dq   (trapezoid rule on the measured points)

Points with I <= 0 are skipped: after the subtractions they are noise or leftovers (mostly at high q),
and with the q^2 weight they can make Q* negative. The default window is q 0.003-0.15 A^-1: below
0.003 sit the beam-stop-edge points, above 0.15 the subtraction leftovers (FC_ASWAXS_Zn test, 12-19).

For the particle (excess) scattering Q* = 2 pi^2 phi (1 - phi) delta_rho^2: the amount of material
times its contrast squared. It is therefore taken from the final curve, after the solvent / Empty
and fluorescence subtractions. Normalizing before subtracting would scale sample and solvent by
different factors, and the solvent would no longer cancel.

Every energy is divided by its own Q*. In ASAXS delta_rho^2 changes with f' near the edge, so this
also removes most of the anomalous intensity change; the normalized curves compare shapes.

I / Q* does not depend on the absolute scale (a CF multiplies I and Q* alike), so the XAnoS export
writes CF = 1 and Thickness = 1 for a normalized sample; its GC CF stays in the metadata.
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


def normalize(intensity: np.ndarray, sigma: np.ndarray, invariant: Invariant) -> tuple[np.ndarray, np.ndarray]:
    """I / Q* and its error, the Q* uncertainty added in quadrature."""
    intensity = np.asarray(intensity, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    relative = invariant.sigma / invariant.value
    return intensity / invariant.value, np.sqrt(sigma**2 + (intensity * relative) ** 2) / invariant.value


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


def normalized_rows(group: h5py.Group, rows: int) -> np.ndarray:
    """Per row: True when that curve of the group was divided by its invariant."""
    if not isinstance(group, h5py.Group) or "invariant_Q" not in group:
        return np.zeros(rows, dtype=bool)
    values = np.asarray(group["invariant_Q"][()], dtype=float).reshape(-1)
    flags = np.isfinite(values) & (values > 0)
    if flags.size == rows:
        return flags
    return np.full(rows, bool(flags[0])) if flags.size == 1 else np.resize(flags, rows)
