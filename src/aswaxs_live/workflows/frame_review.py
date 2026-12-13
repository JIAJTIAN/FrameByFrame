"""Data for the Dashboard's Frame Outliers review (no Qt).

Reads one detector analysis HDF5 (read-only) and returns, per group, every frame's
integrated monitor-normalized intensity against energy, its frame population and
whether it was kept, plus the energy-trend result of each energy. Files reduced
before the energy-trend check (6.9.0) have no stored per-frame totals or populations:
they are worked out again from the frame curves in ``frame_stability_qc``, with the
same population rule the reducer uses, and the energy-trend check is run on them for
display only (``trend_checked`` False: Redo Analysis applies it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import h5py
import numpy as np

from aswaxs_live.reduction.energy_trend import (
    CHOICE_ALL_FRAMES,
    STATUS_HUMAN,
    STATUS_NOT_CHECKED,
    STATUS_OFF_TREND,
    STATUS_SWITCHED,
    EnergyFrames,
    band_features,
    select_group_frames,
)
from aswaxs_live.workflows.task import TaskSpec


REDUCTION = "/entry/process_01_reduction"
STATUS_TEXT = {
    STATUS_SWITCHED: "majority off trend, minority used",
    STATUS_OFF_TREND: "off trend, no population fits",
    STATUS_HUMAN: "your choice",
    STATUS_NOT_CHECKED: "not trend-checked",
    "": "on trend",
}


@dataclass
class EnergyReview:
    energy_index: int
    energy_kev: float
    frame_index: np.ndarray
    total: np.ndarray  # integrated monitor-normalized I per frame
    accepted: np.ndarray
    reason: list[str]
    population: np.ndarray  # per frame, -1 = in none
    status: str = STATUS_NOT_CHECKED
    population_sizes: list[int] = field(default_factory=list)
    chosen_population: int = 0
    excess: float = float("nan")  # worst band, log units

    @property
    def split(self) -> bool:
        return len(self.population_sizes) > 1

    @property
    def flagged(self) -> bool:
        return self.status in (STATUS_SWITCHED, STATUS_OFF_TREND, STATUS_HUMAN) or self.split

    def population_median(self, population: int) -> float:
        values = self.total[self.population == population]
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else float("nan")


@dataclass
class GroupReview:
    group_index: int
    title: str
    energies: list[EnergyReview]  # sorted by energy


@dataclass
class FrameReview:
    detector: str
    path: Path
    groups: list[GroupReview]
    trend_checked: bool  # False for files reduced before the energy-trend check

    def flagged(self) -> list[tuple[GroupReview, EnergyReview]]:
        return [(group, energy) for group in self.groups for energy in group.energies if energy.flagged]


def group_titles(task: TaskSpec | None, num_groups: int) -> dict[int, str]:
    """Group number -> "Group N · role" from the task's roles (detector files store none)."""
    roles: dict[int, list[str]] = {}
    if task is not None:
        for label, group in task.role_groups().items():
            roles.setdefault(group, []).append(label)
        for pair in task.asaxs_pairs if task.is_asaxs_mode() else ():
            roles.setdefault(int(pair.sample_group), []).append(pair.output_name)
            if pair.solvent_group:
                roles.setdefault(int(pair.solvent_group), []).append(f"solvent ({pair.output_name})")
        for group, name in task.saxs_group_name_map().items():
            if name:
                roles.setdefault(int(group), []).append(name)
    return {
        group: f"Group {group}" + (" · " + ", ".join(dict.fromkeys(roles[group])) if group in roles else "")
        for group in range(1, max(num_groups, max(roles, default=0)) + 1)
    }


def _text(values) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _qc_curves(handle: h5py.File, energy_index: int, group_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    name = f"{REDUCTION}/frame_stability_qc/series/E{energy_index:03d}_G{group_index:03d}"
    group = handle.get(name)
    if group is None or "intensity_common" not in group:
        return None
    return (
        np.asarray(group["frame_index"][()], dtype=int),
        np.asarray(group["q_common"][()], dtype=float),
        np.asarray(group["intensity_common"][()], dtype=float),
    )


def load_frame_review(path: Path, detector: str, task: TaskSpec | None = None) -> FrameReview:
    path = Path(path)
    with h5py.File(path, "r") as handle:
        log = handle[f"{REDUCTION}/frame_filter_log"]
        energy_index = np.asarray(log["energy_index"][()], dtype=int)
        group_index = np.asarray(log["group_index"][()], dtype=int)
        frame_index = np.asarray(log["frame_index"][()], dtype=int)
        accepted = np.asarray(log["accepted"][()], dtype=bool)
        reasons = _text(log["rejection_reason"][()])
        stored_total = np.asarray(log["frame_total_intensity"][()], dtype=float) if "frame_total_intensity" in log else None
        stored_population = np.asarray(log["population"][()], dtype=int) if "population" in log else None

        data = handle[f"{REDUCTION}/data"]
        energies = {
            (int(e), int(g)): float(value)
            for e, g, value in zip(data["energy_index"][()], data["group_index"][()], data["energy"][()])
        }
        trend = handle.get(f"{REDUCTION}/energy_trend_qc")
        trend_rows: dict[tuple[int, int], dict] = {}
        if trend is not None:
            statuses = _text(trend["status"][()])
            sizes = _text(trend["population_sizes"][()])
            for row, (g, e) in enumerate(zip(trend["group_index"][()], trend["energy_index"][()])):
                excess = np.asarray(trend["excess"][row], dtype=float)
                trend_rows[(int(e), int(g))] = {
                    "status": statuses[row],
                    "sizes": [int(value) for value in sizes[row].split(",") if value.strip()],
                    "chosen": int(trend["chosen_population"][row]),
                    "excess": float(np.nanmax(excess)) if np.any(np.isfinite(excess)) else float("nan"),
                }

        groups: list[GroupReview] = []
        num_groups = int(group_index.max()) if group_index.size else 0
        titles = group_titles(task, num_groups)
        for group in sorted(set(group_index.tolist())):
            reviews: list[EnergyReview] = []
            features: list[np.ndarray | None] = []
            for energy in sorted(set(energy_index[group_index == group].tolist())):
                rows = np.flatnonzero((group_index == group) & (energy_index == energy))
                rows = rows[np.argsort(frame_index[rows], kind="stable")]
                frames = frame_index[rows]
                total = stored_total[rows] if stored_total is not None else np.full(rows.size, np.nan)
                population = stored_population[rows] if stored_population is not None else -np.ones(rows.size, dtype=int)
                info = trend_rows.get((energy, group))
                band = None
                if info is None:
                    curves = _qc_curves(handle, energy, group)
                    if curves is not None:
                        qc_frames, q, intensity = curves
                        lookup = {int(value): row for row, value in enumerate(qc_frames)}
                        order = [lookup.get(int(value)) for value in frames]
                        if all(row is not None for row in order):
                            intensity = intensity[order]
                            band = band_features(intensity)
                            if stored_total is None:
                                total = np.asarray(
                                    [np.trapezoid(row[np.isfinite(row)], q[np.isfinite(row)]) for row in intensity]
                                )
                info = info or {"status": STATUS_NOT_CHECKED, "sizes": [], "chosen": 0, "excess": float("nan")}
                features.append(band)
                reviews.append(
                    EnergyReview(
                        energy_index=int(energy),
                        energy_kev=energies.get((energy, group), float("nan")),
                        frame_index=frames,
                        total=np.asarray(total, dtype=float),
                        accepted=accepted[rows],
                        reason=[reasons[row] for row in rows],
                        population=np.asarray(population, dtype=int),
                        status=info["status"],
                        population_sizes=list(info["sizes"]),
                        chosen_population=int(info["chosen"]),
                        excess=float(info["excess"]),
                    )
                )
            if trend is None:
                _preview_trend(reviews, features)
            reviews.sort(key=lambda item: (np.nan_to_num(item.energy_kev, nan=1e9), item.energy_index))
            groups.append(GroupReview(group_index=int(group), title=titles.get(int(group), f"Group {group}"), energies=reviews))
    return FrameReview(detector=detector, path=path, groups=groups, trend_checked=trend is not None)


def _preview_trend(reviews: list[EnergyReview], features: list[np.ndarray | None]) -> None:
    """Older file: run the energy-trend check on the stored frame curves, for display only."""
    usable = [(review, band) for review, band in zip(reviews, features) if band is not None]
    if not usable:
        return
    frames = [
        EnergyFrames(review.energy_index, 0, review.energy_kev, review.total, band) for review, band in usable
    ]
    for (review, _band), energy, decision in zip(usable, frames, select_group_frames(frames, zmax=3.5)):
        review.status = decision.status
        review.population_sizes = list(decision.population_sizes)
        review.chosen_population = int(decision.chosen_population)
        review.population = np.asarray(decision.frame_population, dtype=int)
        finite = decision.excess[np.isfinite(decision.excess)]
        review.excess = float(np.max(finite)) if finite.size else float("nan")


def population_curves(path: Path, energy_index: int, group_index: int, population: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """q and the mean frame curve of each population (-1 = frames in none) at one energy/group."""
    with h5py.File(path, "r") as handle:
        curves = _qc_curves(handle, energy_index, group_index)
    if curves is None:
        return np.empty(0), {}
    _, q, intensity = curves
    means: dict[int, np.ndarray] = {}
    if intensity.shape[0] != population.size:
        return q, {0: np.nanmean(intensity, axis=0)}
    for label in sorted(set(population.tolist())):
        with np.errstate(invalid="ignore"):
            means[int(label)] = np.nanmean(intensity[population == label], axis=0)
    return q, means


def neighbour_averages(path: Path, review: GroupReview, energy_index: int) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """The group averages (q, I) of the energies on either side of ``energy_index``."""
    order = [item.energy_index for item in review.energies]
    if energy_index not in order:
        return []
    position = order.index(energy_index)
    wanted = [order[index] for index in (position - 1, position + 1) if 0 <= index < len(order)]
    out: list[tuple[float, np.ndarray, np.ndarray]] = []
    with h5py.File(path, "r") as handle:
        data = handle[f"{REDUCTION}/data"]
        e_index = np.asarray(data["energy_index"][()], dtype=int)
        g_index = np.asarray(data["group_index"][()], dtype=int)
        q_all = data["q"]
        i_all = data["I"]
        energy = np.asarray(data["energy"][()], dtype=float)
        for target in wanted:
            rows = np.flatnonzero((e_index == target) & (g_index == review.group_index))
            if rows.size:
                row = int(rows[0])
                q = np.asarray(q_all[row] if q_all.ndim == 2 else q_all[()], dtype=float)
                out.append((float(energy[row]), q, np.asarray(i_all[row], dtype=float)))
    return out


def choice_key(detector: str, group_index: int, energy_index: int) -> str:
    return f"{detector}:{int(group_index)}:{int(energy_index)}"


def choice_from_text(value: str | None) -> int | None:
    """Task choice text -> population index (0-based), CHOICE_ALL_FRAMES, or None (automatic)."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text == "all":
        return CHOICE_ALL_FRAMES
    if re.fullmatch(r"\d+", text) and int(text) >= 1:
        return int(text) - 1
    return None


def choice_to_text(choice: int | None) -> str | None:
    if choice is None:
        return None
    return "all" if choice == CHOICE_ALL_FRAMES else str(int(choice) + 1)
