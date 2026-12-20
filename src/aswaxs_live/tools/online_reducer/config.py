from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


MODE_SAXS_WAXS = "saxs_waxs"
MODE_SINGLE = "single"
DETECTOR_MODES = (MODE_SAXS_WAXS, MODE_SINGLE)
DETECTOR_KEYS = ("Pil300K", "Eig1M")
DETECTOR_LABELS = {"Pil300K": "SAXS", "Eig1M": "WAXS"}


@dataclass(frozen=True)
class DetectorSetup:
    """Everything the receiver and the engine need for one detector."""

    key: str            # Pil300K or Eig1M: table column, SAXS/WAXS label
    endpoint: str
    bluesky_name: str   # name in the event field <name>_hdf1_full_file_name
    poni: str
    mask: str
    monitor_key: str

    @property
    def label(self) -> str:
        return DETECTOR_LABELS.get(self.key, self.key)


@dataclass
class OnlineConfig:
    sample_name: str = "online_aswaxs"
    # "saxs_waxs": both detectors, settings below; "single": one detector, single_* settings.
    detector_mode: str = MODE_SAXS_WAXS
    saxs_endpoint: str = "tcp://164.54.169.92:5551"
    waxs_endpoint: str = "tcp://164.54.169.92:5552"
    saxs_detector_name: str = "Pil300K"
    waxs_detector_name: str = "Eig1M"
    remote_path_prefix: str = ""
    local_path_prefix: str = ""
    pil300k_poni: str = ""
    pil300k_mask: str = ""
    eig1m_poni: str = ""
    eig1m_mask: str = ""
    dataset_path: str = "entry/data/data"
    # Both detectors are normalized by the SAXS beam stop when both are in.
    pair_monitor_key: str = "SPDS"
    # Single-detector mode keeps its own settings, so switching modes never
    # overwrites the SAXS + WAXS calibration. Empty fields are filled in the
    # window from the chosen detector's SAXS + WAXS settings.
    single_detector: str = "Eig1M"
    single_endpoint: str = ""
    single_detector_name: str = ""
    single_poni: str = ""
    single_mask: str = ""
    single_monitor_key: str = ""
    npt: int = 1000
    # Longest wait for a raw file the detector is still writing; finished files are read at once.
    file_ready_timeout_seconds: float = 2.0
    # Folder of the last PONI / mask picked in a Browse dialog (remembered across sessions).
    calibration_dir: str = ""
    # Opened from the Dashboard: each finished plan becomes a Needs Attention task (6.26.0).
    add_finished_plans_to_queue: bool = True

    def detectors(self) -> tuple[DetectorSetup, ...]:
        """The detectors this mode reduces, SAXS first."""
        if self.detector_mode == MODE_SINGLE:
            return (
                DetectorSetup(
                    key=self.single_detector,
                    endpoint=self.single_endpoint,
                    bluesky_name=self.single_detector_name or self.single_detector,
                    poni=self.single_poni,
                    mask=self.single_mask,
                    monitor_key=self.single_monitor_key,
                ),
            )
        return (
            DetectorSetup("Pil300K", self.saxs_endpoint, self.saxs_detector_name or "Pil300K",
                          self.pil300k_poni, self.pil300k_mask, self.pair_monitor_key),
            DetectorSetup("Eig1M", self.waxs_endpoint, self.waxs_detector_name or "Eig1M",
                          self.eig1m_poni, self.eig1m_mask, self.pair_monitor_key),
        )

    def detector_keys(self) -> tuple[str, ...]:
        return tuple(setup.key for setup in self.detectors())

    def detector_setup(self, key: str) -> DetectorSetup:
        for setup in self.detectors():
            if setup.key == key:
                return setup
        raise KeyError(f"{key} is not reduced in this detector mode ({self.detector_mode})")

    def validate(self) -> None:
        """Raise ValueError with a message for the user when the setup cannot run."""
        from .setup_checks import MASK_SUFFIXES, PONI_SUFFIXES, endpoint_problem, file_problem

        if self.detector_mode not in DETECTOR_MODES:
            raise ValueError(f"Unknown detector mode: {self.detector_mode}")
        if self.detector_mode == MODE_SINGLE and self.single_detector not in DETECTOR_KEYS:
            raise ValueError(f"Single detector must be one of {', '.join(DETECTOR_KEYS)}, not {self.single_detector}.")
        setups = self.detectors()
        for setup in setups:
            label = f"{setup.label} ({setup.key})"
            problem = endpoint_problem(setup.endpoint)
            if problem:
                raise ValueError(f"{label} ZMQ endpoint {problem}.")
            if not setup.monitor_key:
                raise ValueError(f"{label} monitor key is empty.")
            for suffixes, what, value in ((PONI_SUFFIXES, "PONI", setup.poni), (MASK_SUFFIXES, "mask", setup.mask)):
                problem = file_problem(value, suffixes, what)
                if problem:
                    if problem.endswith("is not set"):
                        problem = f"{what} file does not exist: (empty)"
                    raise ValueError(f"{label} {problem}")
        if len(setups) == 2:
            first, second = setups
            if _same_file(first.poni, second.poni):
                raise ValueError("SAXS and WAXS use the same PONI file; each detector needs its own.")
            if _same_file(first.mask, second.mask):
                raise ValueError("SAXS and WAXS use the same mask file; each detector needs its own.")
            if first.endpoint == second.endpoint and first.bluesky_name == second.bluesky_name:
                raise ValueError(
                    "SAXS and WAXS share one ZMQ endpoint, so their Bluesky detector names must differ."
                )
        if not self.dataset_path.strip():
            raise ValueError("HDF5 dataset is empty (normally entry/data/data).")
        remote, local = self.remote_path_prefix.strip(), self.local_path_prefix.strip()
        if bool(remote) != bool(local):
            raise ValueError("Raw-file location: fill in both folders, or leave both empty.")
        if remote and not remote.startswith("/"):
            raise ValueError(
                "Raw-file location: the server data folder is a Linux path starting with /, "
                "e.g. /home/chem_epics/chemmat-c51/data."
            )

    def warnings(self) -> list[str]:
        """Problems that do not stop a run but are probably mistakes."""
        found = []
        local = self.local_path_prefix.strip()
        if local and not Path(local).expanduser().is_dir():
            found.append(
                f"The raw-file folder on this PC, {local}, cannot be reached (drive not mapped?). "
                "Every frame will fail until it can."
            )
        return found

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "OnlineConfig":
        if not path.is_file():
            return cls()
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if "pair_monitor_key" not in values and values.get("pil300k_monitor_key"):
            # Before 6.21.1 each detector had its own monitor; SAXS + WAXS now share the SAXS one.
            values["pair_monitor_key"] = values["pil300k_monitor_key"]
        known = cls.__dataclass_fields__
        return cls(**{key: value for key, value in values.items() if key in known})


def _same_file(first: str, second: str) -> bool:
    if not first or not second:
        return False
    try:
        return Path(first).expanduser().resolve() == Path(second).expanduser().resolve()
    except OSError:
        return first == second
