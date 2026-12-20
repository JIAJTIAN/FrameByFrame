"""Task definitions shared by the dashboard and reduction workflows."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path


def safe_name(value: str) -> str:
    """Return a filesystem-safe analysis name."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return cleaned.strip("._") or "analysis"


ANALYSIS_SUFFIX = "_analysis.h5"
# Beam-stop diodes the frames are divided by. With SAXS in (alone or with WAXS) the SAXS
# beam stop (SPDS) normalizes every detector; with WAXS alone, the WAXS beam stop (WPDS).
BEAM_STOP_MONITORS = ("SPDS", "WPDS", "SPD", "WPD", "I0", "Monitor")


def default_monitor_key(detector_mode: str) -> str:
    """Beam-stop monitor for a detector mode ("both", "pil300k" or "eig1m")."""
    return "WPDS" if detector_mode == "eig1m" else "SPDS"


def task_output_dir(sample_root: Path, task_name: str) -> Path:
    """Default output folder: Extracted/<raw folder>, or Extracted/<raw folder>/<task> for a task named otherwise.

    Tasks in one folder share files that are not named after the task (the ASWAXS format
    folders, <detector>/groups, group_summary.csv), so a copied or renamed task gets its own.
    """
    sample_root = Path(sample_root)
    base = sample_root.parent / "Extracted" / sample_root.name
    name = safe_name(task_name) if str(task_name or "").strip() else safe_name(sample_root.name)
    return base if name == safe_name(sample_root.name) else base / name


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


@dataclass
class AsaxsPair:
    output_name: str
    sample_group: int
    solvent_group: int
    # Total energy offset (eV, added to Mono_Energy) for this sample and the Air/GC/Empty/solvent
    # curves it is corrected with. None = use the task's Energy offset.
    energy_offset_ev: float | None = None

    def cli_value(self) -> str:
        base = f"{self.output_name}:{self.sample_group}:{self.solvent_group}"
        if self.energy_offset_ev is None:
            return base
        return f"{base}:{float(self.energy_offset_ev)!r}"


@dataclass
class TaskSpec:
    task_name: str
    raw_folder: str
    output_dir: str
    num_energies: int
    num_groups: int
    num_frames: int
    pil300k_poni: str
    pil300k_mask: str
    eig1m_poni: str
    eig1m_mask: str
    pil300k_files: list[str] = field(default_factory=list)
    eig1m_files: list[str] = field(default_factory=list)
    detector_mode: str = "both"
    reduction_mode: str = "asaxs"
    capillary_thickness: float = 0.15
    gc_thickness: float = 0.1055
    # q window (A^-1) of the glassy-carbon calibration factor fit (default 0.04-0.07 since 6.24.0;
    # tasks saved before 6.21.0 had no range and load with the former fixed 0.03-0.20).
    gc_q_min: float = 0.04
    gc_q_max: float = 0.07
    # Added to the Mono_Energy metadata of every frame: E = E_metadata + offset (eV).
    energy_offset_ev: float = 0.0
    # Solvent scale alpha: I_net = I_sample - alpha * I_solvent. "fit" fits one alpha per pair over
    # all energies (sample = alpha*solvent + P*q^-4 in the q window); solvent_scale is the Task
    # Builder's one-energy estimate and the fallback. "fixed" subtracts solvent_scale x solvent.
    # "none" subtracts the solvent as measured (alpha = 1); solvent_scale is only kept for the form.
    solvent_scale_mode: str = "fit"
    solvent_scale: float = 1.0
    solvent_scale_q_min: float = 0.30
    solvent_scale_q_max: float = 0.55
    # n of the particle term P*q^-n in the fit window; 0 = fit n. 4 = compact particles (Porod).
    solvent_scale_exponent: float = 4.0
    # Solvent path thickness (same units as capillary_thickness). Mode "thickness" subtracts with
    # alpha = capillary_thickness / solvent_thickness; with solvent_scale_sets_thickness the run
    # uses alpha_fit x solvent_thickness as the sample thickness for XAnoS CF/thickness scaling.
    solvent_thickness: float = 0.15
    solvent_scale_sets_thickness: bool = False
    # Invariant normalization (6.24.0): the final sample curve divided by Q* = int q^2 I dq, taken
    # after the background and fluorescence subtraction. invariant_whole_q uses every measured point;
    # otherwise invariant_q_min..max (A^-1). Every energy is divided by its own Q*.
    invariant_normalization: bool = False
    invariant_whole_q: bool = False
    invariant_q_min: float = 0.003  # beam-stop edge below, subtraction leftovers above (Zn test 12-19)
    invariant_q_max: float = 0.15
    gc_group: int | None = 1
    air_group: int | None = 2
    empty_group: int | None = 3
    cores: int = max(1, os.cpu_count() or 1)
    pattern: str = "*.h5"
    dataset_path: str = "entry/data/data"
    pil300k_monitor_key: str = "SPDS"
    eig1m_monitor_key: str = "WPDS"
    # Monitor offset b0 (6.21.0): frames are normalized by monitor - b0. "auto" fits b0 from blocks
    # where the beam changed (vs. monitor_reference_key) and applies it only if the fit passes its
    # checks; "manual" applies the per-detector value below; "off" = the former normalization.
    monitor_offset_mode: str = "auto"
    monitor_reference_key: str = "MonitorS"
    pil300k_monitor_offset: float = 0.0
    eig1m_monitor_offset: float = 0.0
    npt: int = 1000
    unit: str = "q_A^-1"
    asaxs_pairs: list[AsaxsPair] = field(default_factory=list)
    # SAXS only: the sample name of each group, in group order ("" = unnamed).
    saxs_group_names: list[str] = field(default_factory=list)
    # A person's frame-population choices from the Frame Outliers review:
    # "<detector>:<group>:<energy>" -> population number (1 = largest) or "all".
    population_choices: dict[str, str] = field(default_factory=dict)
    pil300k_count: int = 0
    eig1m_count: int = 0
    analysis_h5_path: str = ""
    status: str = "Ready"
    message: str = ""
    last_run_seconds: float | None = None
    last_run_finished_at: str = ""

    @property
    def solvent_scale_q_range(self) -> tuple[float, float]:
        return (float(self.solvent_scale_q_min), float(self.solvent_scale_q_max))

    @property
    def thickness_ratio(self) -> float:
        """Sample / solvent thickness: the alpha of mode "thickness"."""
        solvent = float(self.solvent_thickness or 0.0)
        return float(self.capillary_thickness) / solvent if solvent > 0 else 1.0

    @property
    def gc_q_range(self) -> tuple[float, float]:
        low, high = float(self.gc_q_min), float(self.gc_q_max)
        return (min(low, high), max(low, high))

    def invariant_settings(self) -> dict[str, object]:
        """The reducer's invariant options: q range None = the whole measured range."""
        low, high = sorted((float(self.invariant_q_min), float(self.invariant_q_max)))
        return {
            "invariant_normalization": bool(self.invariant_normalization),
            "invariant_q_range": None if self.invariant_whole_q else [low, high],
        }

    def solvent_scale_settings(self) -> dict[str, object]:
        mode = str(self.solvent_scale_mode)
        return {
            "solvent_scale_mode": mode,
            "solvent_scale": (
                self.thickness_ratio if mode == "thickness" else 1.0 if mode == "none" else float(self.solvent_scale)
            ),
            "solvent_thickness": float(self.solvent_thickness),
            "solvent_scale_sets_thickness": bool(self.solvent_scale_sets_thickness) and mode == "fit",
            "solvent_scale_q_range": list(self.solvent_scale_q_range),
            "solvent_scale_exponent": float(self.solvent_scale_exponent),
        }

    @property
    def raw_path(self) -> Path:
        return Path(self.raw_folder).expanduser().resolve()

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()

    @property
    def expected_files_per_detector(self) -> int:
        return int(self.num_energies) * int(self.num_groups) * int(self.num_frames)

    @property
    def sequence_label(self) -> str:
        return f"{self.num_energies}E {self.num_groups}G {self.num_frames}F"

    @property
    def pair_label(self) -> str:
        return ", ".join(pair.output_name for pair in self.asaxs_pairs) or "-"

    def detector_dir(self, detector: str) -> Path:
        return self.raw_path / detector

    def detector_files(self, detector: str) -> list[Path]:
        values = self.pil300k_files if detector == "Pil300K" else self.eig1m_files
        return [Path(value).expanduser().resolve() for value in values]

    def raw_source_roots(self) -> list[Path]:
        roots: list[Path] = []
        if self.raw_folder:
            roots.append(self.raw_path)
        for detector in ("Pil300K", "Eig1M"):
            for path in self.detector_files(detector):
                parent = path.parent
                roots.append(parent.parent if parent.name in {"Pil300K", "Eig1M"} else parent)
        unique: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            key = str(root)
            if key not in seen:
                unique.append(root)
                seen.add(key)
        return unique

    def has_selected_files(self, detector: str | None = None) -> bool:
        if detector == "Pil300K":
            return bool(self.pil300k_files)
        if detector == "Eig1M":
            return bool(self.eig1m_files)
        return bool(self.pil300k_files or self.eig1m_files)

    @property
    def source_label(self) -> str:
        return "selected HDF5 files" if self.has_selected_files() else "detector folders"

    def sample_root(self) -> Path | None:
        """The raw sample folder (the one holding Pil300K/ and Eig1M/), if known."""
        if str(self.raw_folder or "").strip():
            return Path(self.raw_folder).expanduser()
        for detector in ("Pil300K", "Eig1M"):
            values = self.pil300k_files if detector == "Pil300K" else self.eig1m_files
            if values:
                parent = Path(values[0]).expanduser().parent
                return parent.parent if parent.name in {"Pil300K", "Eig1M"} else parent
        return None

    def detector_output_dir(self, detector: str) -> Path:
        return self.output_path / detector

    def detector_analysis_h5_path(self, detector: str) -> Path:
        return self.detector_output_dir(detector) / f"{safe_name(self.task_name)}_{detector}_analysis.h5"

    def combined_h5_path(self) -> Path:
        return self.output_path / f"{safe_name(self.task_name)}{ANALYSIS_SUFFIX}"

    def active_detectors(self) -> tuple[str, ...]:
        mode = str(self.detector_mode or "both")
        if mode == "pil300k":
            return ("Pil300K",)
        if mode == "eig1m":
            return ("Eig1M",)
        return ("Pil300K", "Eig1M")

    @property
    def detector_label(self) -> str:
        return " + ".join(self.active_detectors())

    def is_asaxs_mode(self) -> bool:
        return str(self.reduction_mode or "asaxs") == "asaxs"

    def is_saxs_mode(self) -> bool:
        return str(self.reduction_mode or "asaxs") == "saxs"

    def role_groups(self) -> dict[str, int]:
        """GC / air / empty group numbers, ASAXS only.

        SAXS only runs no GC, air or empty correction and the Samples page hides
        those fields, so whatever they hold (the defaults 1, 2, 3) means nothing.
        """
        if not self.is_asaxs_mode():
            return {}
        return {
            role: int(group)
            for role, group in (("GC", self.gc_group), ("air", self.air_group), ("empty", self.empty_group))
            if group
        }

    def saxs_group_name_list(self) -> list[str]:
        """SAXS only: one sample name per group (empty for unnamed groups)."""
        names = self.saxs_group_name_map()
        return [names.get(index, "") for index in range(1, int(self.num_groups) + 1)]

    def detector_population_choices(self, detector: str) -> list[str]:
        """The reducer's ``--population-choice`` values for one detector, sorted by group and energy."""
        values = []
        for key, pop in self.population_choices.items():
            parts = str(key).split(":")
            if len(parts) != 3 or parts[0] != detector:
                continue
            try:
                group, energy = int(parts[1]), int(parts[2])
            except ValueError:
                continue
            values.append((group, energy, str(pop).strip().lower()))
        return [f"{group}:{energy}={pop}" for group, energy, pop in sorted(values)]

    def saxs_group_name_map(self) -> dict[int, str]:
        """1-based group number -> sample name, for the groups that have one."""
        return {
            index: str(name).strip()
            for index, name in enumerate(self.saxs_group_names[: int(self.num_groups)], start=1)
            if str(name).strip()
        }

    def xanos_output_name(self) -> str:
        for pair in self.asaxs_pairs:
            name = str(pair.output_name).strip()
            if name:
                return name
        return ""

    @property
    def last_run_label(self) -> str:
        if self.last_run_seconds is None:
            return "not recorded"
        return _format_duration(self.last_run_seconds)

