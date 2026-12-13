"""Frame selection that also uses each group's trend across adjacent energies.

Why the trend is a fair test
----------------------------
Below an absorption edge the real anomalous term f'(E) falls steadily towards its
minimum at the edge, while f''(E) stays small and nearly constant. The ASAXS
intensity at fixed q is therefore a smooth, quadratic function of f'(E), and it
changes monotonically as the energy approaches the edge (Stuhrmann 1985;
Ballauff & Jusufi 2006; Sztucki et al. 2012). Groups without the resonant element
(glassy carbon, air, empty cell, solvent) change with energy only through
absorption, detector and monitor efficiency, which are smooth too.

Real scans (FC_AuSiO2 and Mo132, 2026-12) confirm it per group: between adjacent
energies, every group's intensity changes monotonically. The few exceptions are
genuine and small: air and the empty cell can pass through a shallow minimum.
None of them falls more than 4 % outside its neighbours' range. An Empty
energy that had picked up particle scattering fell 64-410 % outside.

The test (per detector group, never between groups)
---------------------------------------------------
* Within each energy the frames are split into populations: frames that agree
  within the frame-to-frame noise in three q bands.
* Each energy's population must lie between its two neighbouring energies (the
  monotonic bracket; also the brackets that skip one neighbour, so two adjacent bad
  energies cannot vouch for each other), within ``tolerance`` (log units, ~relative). Curvature does
  not matter for this test, so the steep change at the edge is not penalised. The
  first and last energies have one neighbour only. They are compared with a
  straight continuation from the two nearest energies, at twice the tolerance.
* The worst energy is taken out first, so one bad energy cannot spoil its
  neighbours' brackets.
* By default an energy uses all its frames, exactly as the old filter did. If that
  fails the test and a population passes, the population takes over. This catches
  bad frames that are the majority, whether they form one block or wander. If no
  population passes, the energy is flagged and its frames are kept, because no data
  is invented.
* The within-energy filter (MAD modified z on total intensity, ``zmax``) then
  runs: on all frames, as before, or centred on the chosen population.

Plain numpy, so it can be tested without detector data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import warnings

import numpy as np


BAND_NAMES = ("low_q", "mid_q", "high_q")
# Band edges as fractions of the q points (q grids are linear in q, so the low-q band is
# kept narrow where SAXS changes fastest).
BAND_EDGES = (0.0, 0.1, 1.0 / 3.0, 1.0)
LINK_SIGMA = 6.0  # frames closer than this many noise sigmas in every band belong together
MIN_POPULATION_FRACTION = 0.1
MIN_POPULATION_FRAMES = 3
DEFAULT_TOLERANCE = 0.10  # log units (~10 %) outside the neighbours' bracket
END_TOLERANCE_FACTOR = 2.0
MIN_TREND_ENERGIES = 4
NOISE_FLOOR = 1e-4  # relative noise floor so identical (synthetic) frames do not divide by zero

STATUS_OK = ""
STATUS_SWITCHED = "energy_trend_minority"  # majority off the trend, a smaller population on it
STATUS_OFF_TREND = "energy_off_trend"  # no population on the trend; frames kept, energy flagged
STATUS_NOT_CHECKED = "trend_not_checked"  # too few energies or no frames
STATUS_HUMAN = "human_choice"  # a person chose the population (or all frames) for this energy
CHOICE_ALL_FRAMES = -1  # human choice: no population, the plain within-energy filter on all frames


@dataclass
class Population:
    members: np.ndarray  # indices into the energy's frames
    center: np.ndarray  # median band features (log units)

    @property
    def size(self) -> int:
        return int(self.members.size)


@dataclass
class EnergyFrames:
    """The frames of one energy and group: total intensity and band features per frame."""

    energy_index: int
    group_index: int
    energy_kev: float | None
    totals: np.ndarray  # per-frame total intensity (the metric of the within-energy filter)
    features: np.ndarray  # (frames, 3) log band means
    populations: list[Population] = field(init=False)

    def __post_init__(self) -> None:
        self.totals = np.asarray(self.totals, dtype=float).reshape(-1)
        self.features = np.atleast_2d(np.asarray(self.features, dtype=float))
        self.populations = find_populations(self.features)

    @classmethod
    def from_curves(
        cls,
        energy_index: int,
        group_index: int,
        energy_kev: float | None,
        totals: np.ndarray,
        intensity: np.ndarray,
    ) -> "EnergyFrames":
        return cls(energy_index, group_index, energy_kev, totals, band_features(intensity))


@dataclass
class EnergyDecision:
    energy_index: int
    group_index: int
    energy_kev: float | None
    keep: np.ndarray  # bool per frame
    chosen_population: int  # index into populations (0 = largest); CHOICE_ALL_FRAMES = all frames (default)
    chosen_members: np.ndarray  # frame indices of the chosen population
    frame_population: np.ndarray  # per frame: population index (0 = largest), -1 = in none
    population_sizes: list[int]
    status: str
    excess: np.ndarray  # log units per band outside the bracket / continuation (nan if not checked)
    tolerance: float  # log units (nan if not checked)

    @property
    def switched(self) -> bool:
        return self.status == STATUS_SWITCHED

    @property
    def off_trend(self) -> bool:
        return self.status == STATUS_OFF_TREND


def excess_text(excess: float) -> str:
    """Log-unit excess -> "+12%" or, beyond doubling, "x61" (as shown in the Dashboard)."""
    if not np.isfinite(excess):
        return "-"
    ratio = float(np.exp(excess))
    return f"×{ratio:.3g}" if ratio >= 2.0 else f"{100 * (ratio - 1):.0f}%"


def band_features(intensity: np.ndarray) -> np.ndarray:
    """log of the mean intensity in the low-, mid- and high-q bands, one row per frame."""
    intensity = np.atleast_2d(np.asarray(intensity, dtype=float))
    n_q = intensity.shape[1]
    columns = []
    for start, stop in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        lo = int(math.floor(start * n_q))
        hi = min(n_q, max(lo + 1, int(math.floor(stop * n_q))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean = np.nanmean(intensity[:, lo:hi], axis=1)
        positive = np.isfinite(mean) & (mean > 0)
        columns.append(np.where(positive, np.log(np.where(positive, mean, 1.0)), np.nan))
    return np.column_stack(columns)


NOISE_WINDOW = 4  # consecutive frames per window for the noise estimate


def _robust_sigma(values: np.ndarray) -> float:
    """Frame-to-frame noise of one band, from the quietest runs of consecutive frames.

    The spread of all frames is useless when the majority wanders (beam or sample trouble for
    part of the series), so the noise is the lower quartile of the spreads of every run of
    ``NOISE_WINDOW`` consecutive frames, never more than the MAD of all frames.
    """
    values = values[np.isfinite(values)]
    if values.size < 2:
        return NOISE_FLOOR
    sigma = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    if values.size >= NOISE_WINDOW + 1:
        windows = np.lib.stride_tricks.sliding_window_view(values, NOISE_WINDOW)
        spread = np.std(windows, axis=1, ddof=1)
        quiet = float(np.percentile(spread, 25))
        if quiet > 0:
            sigma = min(sigma, quiet) if sigma > 0 else quiet
    elif values.size >= 3:
        diff = 1.4826 * float(np.median(np.abs(np.diff(values)))) / math.sqrt(2.0)
        if diff > 0:
            sigma = min(sigma, diff) if sigma > 0 else diff
    return max(sigma, NOISE_FLOOR)


def find_populations(features: np.ndarray) -> list[Population]:
    """Split one energy's frames into populations, largest first.

    Frames are linked when they differ by less than ``LINK_SIGMA`` noise sigmas in every
    band (single linkage). Groups smaller than ``MIN_POPULATION_FRACTION`` of the frames
    (at least ``MIN_POPULATION_FRAMES``) are single outliers, not candidates.
    """
    features = np.atleast_2d(np.asarray(features, dtype=float))
    n_frames = features.shape[0]
    index = np.flatnonzero(np.all(np.isfinite(features), axis=1))
    if index.size == 0:
        return []
    sigma = np.asarray([_robust_sigma(features[index, band]) for band in range(features.shape[1])])
    scaled = features[index] / sigma
    labels = -np.ones(index.size, dtype=int)
    current = 0
    for start in range(index.size):
        if labels[start] >= 0:
            continue
        labels[start] = current
        stack = [start]
        while stack:
            row = stack.pop()
            near = np.max(np.abs(scaled - scaled[row]), axis=1) <= LINK_SIGMA
            new = np.flatnonzero(near & (labels < 0))
            labels[new] = current
            stack.extend(new.tolist())
        current += 1
    minimum = max(MIN_POPULATION_FRAMES, int(math.ceil(MIN_POPULATION_FRACTION * n_frames)))
    if n_frames < 2 * MIN_POPULATION_FRAMES:
        minimum = 1
    populations = [
        Population(members=index[labels == label], center=np.median(features[index[labels == label]], axis=0))
        for label in range(current)
        if np.count_nonzero(labels == label) >= minimum
    ]
    if not populations:
        # Every frame is its own island (very noisy series): all frames are one population.
        populations.append(Population(members=index, center=np.median(features[index], axis=0)))
    populations.sort(key=lambda pop: -pop.size)
    return populations


def _excess(
    value: np.ndarray, centers: np.ndarray, valid: np.ndarray, k: int, skip: bool = True
) -> tuple[np.ndarray, float]:
    """How far ``value`` lies outside the bracket of energy k's nearest valid neighbours.

    Returns (excess per band in log units, tolerance factor: 1 inside, END_TOLERANCE_FACTOR
    at the ends). Energies are in the order of ``centers`` (sorted by energy).
    """
    others = np.flatnonzero(valid)
    others = others[others != k]
    left = others[others < k]
    right = others[others > k]
    if left.size and right.size:
        # The nearest pair, and the pairs that skip one neighbour on either side, so that two
        # adjacent bad energies cannot vouch for each other. On a monotonic curve the skipping
        # brackets are only wider, so a good energy still lies inside them.
        pairs = [(left[-1], right[0])]
        if skip and left.size >= 2:
            pairs.append((left[-2], right[0]))
        if skip and right.size >= 2:
            pairs.append((left[-1], right[1]))
        worst = np.zeros_like(value, dtype=float)
        for a_index, b_index in pairs:
            a, b = centers[a_index], centers[b_index]
            low, high = np.minimum(a, b), np.maximum(a, b)
            worst = np.maximum(worst, np.maximum(value - high, 0.0) + np.maximum(low - value, 0.0))
        return worst, 1.0
    if left.size >= 2:
        near, far, steps = left[-1], left[-2], k - left[-1]
    elif right.size >= 2:
        near, far, steps = right[0], right[1], right[0] - k
    else:
        return np.full(value.shape, np.nan), END_TOLERANCE_FACTOR
    # Straight continuation in energy order (scans are spaced evenly in E or in f').
    slope = (centers[near] - centers[far]) / abs(near - far)
    prediction = centers[near] + slope * steps
    return np.abs(value - prediction), END_TOLERANCE_FACTOR


def _score(excess: np.ndarray, factor: float, tolerance: float) -> float:
    finite = excess[np.isfinite(excess)]
    return float(np.max(finite)) / (factor * tolerance) if finite.size else 0.0


def select_group_frames(
    energies: list[EnergyFrames],
    zmax: float,
    tolerance: float = DEFAULT_TOLERANCE,
    choices: dict[int, int] | None = None,
) -> list[EnergyDecision]:
    """Choose each energy's frames for one detector group, using the group's own energy trend.

    ``choices`` maps an energy index to a person's decision: a population index (0 = largest)
    or ``CHOICE_ALL_FRAMES``. Those energies are never re-judged by the trend, and their chosen
    population serves their neighbours' brackets. Decisions come back in the order of ``energies``.
    """
    choices = dict(choices or {})
    order = sorted(
        range(len(energies)),
        key=lambda i: (
            energies[i].energy_kev
            if energies[i].energy_kev is not None and np.isfinite(energies[i].energy_kev)
            else float(energies[i].energy_index),
            energies[i].energy_index,
        ),
    )
    ordered = [energies[i] for i in order]
    n_energy = len(ordered)
    n_band = len(BAND_NAMES)
    choice = [CHOICE_ALL_FRAMES] * n_energy  # default: all frames, i.e. exactly the old filter
    status = [STATUS_NOT_CHECKED] * n_energy
    human = np.zeros(n_energy, dtype=bool)
    all_frames = np.zeros(n_energy, dtype=bool)
    for k, item in enumerate(ordered):
        if item.energy_index not in choices:
            continue
        wanted = int(choices[item.energy_index])
        human[k] = True
        if wanted == CHOICE_ALL_FRAMES or not item.populations:
            all_frames[k] = True
        else:
            choice[k] = min(max(wanted, 0), len(item.populations) - 1)
    all_center = []
    for item in ordered:
        finite = np.all(np.isfinite(item.features), axis=1)
        all_center.append(np.median(item.features[finite], axis=0) if finite.any() else np.full(n_band, np.nan))
    excess = np.full((n_energy, n_band), np.nan)
    has_frames = np.asarray(
        [bool(np.any(np.all(np.isfinite(item.features), axis=1))) for item in ordered], dtype=bool
    )
    trend_on = int(np.count_nonzero(has_frames)) >= MIN_TREND_ENERGIES and tolerance > 0

    def centers() -> np.ndarray:
        return np.vstack(
            [
                item.populations[choice[k]].center if choice[k] >= 0 else all_center[k]
                for k, item in enumerate(ordered)
            ]
        ) if n_energy else np.empty((0, n_band))

    if trend_on:
        valid = has_frames.copy()
        off = np.zeros(n_energy, dtype=bool)
        # Take out one energy at a time, at most half of them and never below MIN_TREND_ENERGIES
        # left. Among the energies that fail, remove the one whose removal leaves the others most
        # consistent: a good energy next to a bad one fails too (the bad one is in one of its
        # brackets), but removing it does not fix the bad one, while removing the bad one fixes both.
        def scores_for(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
            out = np.zeros(n_energy)
            for j in np.flatnonzero(mask & ~human):
                row, factor = _excess(values[j], values, mask, j)
                out[j] = _score(row, factor, tolerance)
            return out

        for _ in range(n_energy // 2):
            values = centers()
            scores = scores_for(valid, values)
            failing = np.flatnonzero(scores > 1.0)
            if failing.size == 0 or np.count_nonzero(valid) <= MIN_TREND_ENERGIES:
                break
            # Rank: what is left failing after the removal, then the nearest-neighbour bracket alone
            # (the skipping brackets are only there to expose adjacent bad pairs).
            best_k, best_key = int(failing[0]), (math.inf, 0.0)
            for k in failing:
                trial = valid.copy()
                trial[k] = False
                total = float(np.sum(np.maximum(scores_for(trial, values), 1.0) - 1.0))
                near_row, near_factor = _excess(values[k], values, valid, k, skip=False)
                key = (round(total, 9), -_score(near_row, near_factor, tolerance))
                if key < best_key:
                    best_k, best_key = int(k), key
            valid[best_k] = False
            off[best_k] = True
        values = centers()
        for k in range(n_energy):
            if not has_frames[k]:
                continue
            if human[k]:
                status[k] = STATUS_HUMAN
                excess[k], _ = _excess(values[k], values, valid, k)
                continue
            if not off[k]:
                status[k] = STATUS_OK
                excess[k], _ = _excess(values[k], values, valid, k)
                continue
            best, best_score, best_row = CHOICE_ALL_FRAMES, math.inf, None
            for pop_index, population in enumerate(ordered[k].populations):
                row, factor = _excess(population.center, values, valid, k)
                score = _score(row, factor, tolerance)
                if score < best_score:
                    best, best_score, best_row = pop_index, score, row
            if best >= 0 and best_score <= 1.0:
                choice[k] = best
                status[k] = STATUS_SWITCHED
                excess[k] = best_row
            else:
                status[k] = STATUS_OFF_TREND
                excess[k], _ = _excess(values[k], values, valid, k)

    decisions: list[EnergyDecision | None] = [None] * n_energy
    for k, item in enumerate(ordered):
        if item.populations and choice[k] >= 0:
            keep = filter_around_population(item.totals, item.populations[choice[k]].members, zmax)
        else:
            keep = reject_outliers(item.totals, zmax)
        labels = -np.ones(item.totals.size, dtype=int)
        for pop_index, population in enumerate(item.populations):
            labels[population.members] = pop_index
        decisions[order[k]] = EnergyDecision(
            energy_index=item.energy_index,
            group_index=item.group_index,
            energy_kev=item.energy_kev,
            keep=keep,
            chosen_population=choice[k],
            chosen_members=(
                item.populations[choice[k]].members.copy() if choice[k] >= 0 else np.arange(item.totals.size)
            ),
            frame_population=labels,
            population_sizes=[pop.size for pop in item.populations],
            status=STATUS_HUMAN if human[k] else (status[k] if has_frames[k] else STATUS_NOT_CHECKED),
            excess=excess[k].copy(),
            tolerance=float(tolerance) if trend_on else float("nan"),
        )
    return decisions  # type: ignore[return-value]


def reject_outliers(total_intensities: np.ndarray, zmax: float) -> np.ndarray:
    """The within-energy filter: MAD modified z of total intensity around the median."""
    total_intensities = np.asarray(total_intensities, dtype=float)
    finite = np.isfinite(total_intensities)
    if np.count_nonzero(finite) == 0:
        return np.zeros_like(total_intensities, dtype=bool)
    median = np.median(total_intensities[finite])
    mad = np.median(np.abs(total_intensities[finite] - median))
    if mad == 0:
        return finite
    modified_z = np.full_like(total_intensities, np.inf, dtype=float)
    modified_z[finite] = 0.6745 * (total_intensities[finite] - median) / mad
    return np.abs(modified_z) <= zmax


def filter_around_population(total_intensities: np.ndarray, members: np.ndarray, zmax: float) -> np.ndarray:
    """The within-energy filter centred on a chosen population instead of all frames."""
    total_intensities = np.asarray(total_intensities, dtype=float)
    finite = np.isfinite(total_intensities)
    chosen = total_intensities[np.asarray(members, dtype=int)]
    chosen = chosen[np.isfinite(chosen)]
    if chosen.size == 0:
        return np.zeros_like(total_intensities, dtype=bool)
    median = np.median(chosen)
    mad = np.median(np.abs(chosen - median))
    if mad == 0:
        keep = np.zeros_like(total_intensities, dtype=bool)
        keep[np.asarray(members, dtype=int)] = True
        return keep & finite
    modified_z = np.full_like(total_intensities, np.inf, dtype=float)
    modified_z[finite] = 0.6745 * (total_intensities[finite] - median) / mad
    return np.abs(modified_z) <= zmax
