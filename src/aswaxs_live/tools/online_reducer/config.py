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
    pil300k_monitor_key: str = "SPDS"
    eig1m_monitor_key: str = "WPDS"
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
                          self.pil300k_poni, self.pil300k_mask, self.pil300k_monitor_key),
            DetectorSetup("Eig1M", self.waxs_endpoint, self.waxs_detector_name or "Eig1M",
                          self.eig1m_poni, self.eig1m_mask, self.eig1m_monitor_key),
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
        if not self.sample_name:
            raise ValueError("Fallback title is required.")
        if self.detector_mode not in DETECTOR_MODES:
            raise ValueError(f"Unknown detector mode: {self.detector_mode}")
        if self.detector_mode == MODE_SINGLE and self.single_detector not in DETECTOR_KEYS:
            raise ValueError(f"Single detector must be one of {', '.join(DETECTOR_KEYS)}, not {self.single_detector}.")
        for setup in self.detectors():
            if not setup.endpoint:
                raise ValueError(f"{setup.label} ({setup.key}) ZMQ endpoint is empty.")
            if not setup.monitor_key:
                raise ValueError(f"{setup.label} ({setup.key}) monitor key is empty.")
            for what, value in (("PONI", setup.poni), ("mask", setup.mask)):
                if not value or not Path(value).expanduser().is_file():
                    raise ValueError(f"{setup.label} ({setup.key}) {what} file does not exist: {value or '(empty)'}")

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
        known = cls.__dataclass_fields__
        return cls(**{key: value for key, value in values.items() if key in known})
