"""Setup inputs of the online 1-D reducer: file types, endpoints, calibration and raw-file checks."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.tools.online_reducer import app as app_module
from aswaxs_live.tools.online_reducer.config import MODE_SAXS_WAXS, MODE_SINGLE, DetectorSetup, OnlineConfig
from aswaxs_live.tools.online_reducer.setup_checks import (
    MASK_FILTER,
    PONI_FILTER,
    check_calibration,
    check_raw_file,
    clean_path,
    endpoint_problem,
)

PIL_SHAPE = (619, 487)
_APP = None


def _app() -> QtWidgets.QApplication:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def _poni(path: Path, detector: str) -> str:
    AzimuthalIntegrator(dist=1.0, poni1=0.05, poni2=0.05, detector=detector, wavelength=1e-10).save(str(path))
    return str(path)


def _mask(path: Path, shape, value: int = 0) -> str:
    np.save(path, np.full(shape, value, dtype=np.uint8))
    return str(path)


def _raw(path: Path, shape, monitors: dict[str, float]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("entry/data/data", data=np.ones((1, *shape), dtype=np.float32))
        nd = handle.create_group("entry/instrument/NDAttributes")
        for name, value in monitors.items():
            nd.create_dataset(name, data=value)
        nd.create_dataset("FilePath", data=b"/data")  # text attribute: never offered as a monitor
    return str(path)


def _pair(tmp_path: Path) -> OnlineConfig:
    cal = tmp_path / "cal"
    cal.mkdir(exist_ok=True)
    return OnlineConfig(
        saxs_endpoint="tcp://127.0.0.1:5551", waxs_endpoint="tcp://127.0.0.1:5552",
        pil300k_poni=_poni(cal / "saxs.poni", "Pilatus300k"), pil300k_mask=_mask(cal / "saxs.npy", PIL_SHAPE),
        eig1m_poni=_poni(cal / "waxs.poni", "Pilatus300k"), eig1m_mask=_mask(cal / "waxs.npy", PIL_SHAPE),
    )


# ---- plain checks -------------------------------------------------------------

def test_pasted_paths_lose_their_quotes() -> None:
    assert clean_path('  "C:\\cal\\saxs.poni" ') == "C:\\cal\\saxs.poni"
    assert clean_path("'Y:/a b/x.msk'") == "Y:/a b/x.msk"
    assert clean_path("plain.poni") == "plain.poni"


def test_endpoint_format() -> None:
    assert endpoint_problem("tcp://164.54.169.92:60636") is None
    assert endpoint_problem("tcp://localhost:5551") is None
    assert endpoint_problem("ipc:///tmp/feed") is None
    assert "is empty" in endpoint_problem("")
    assert "tcp://<host>:<port>" in endpoint_problem("164.54.169.92:5551")
    assert "tcp://<host>:<port>" in endpoint_problem("tcp://164.54.169.92")
    assert "outside" in endpoint_problem("tcp://host:70000")


def test_validate_accepts_only_poni_and_mask_types(tmp_path: Path) -> None:
    config = _pair(tmp_path)
    config.validate()
    assert config.sample_name  # kept in the file for old settings, but no longer asked for
    OnlineConfig(**{**config.__dict__, "sample_name": ""}).validate()

    wrong = tmp_path / "cal" / "saxs_poni.txt"
    wrong.write_text("Distance: 1", encoding="utf-8")
    with pytest.raises(ValueError, match=r"PONI file must be \.poni"):
        OnlineConfig(**{**config.__dict__, "pil300k_poni": str(wrong)}).validate()
    image = tmp_path / "cal" / "mask.png"
    image.write_bytes(b"x")
    with pytest.raises(ValueError, match=r"mask file must be \.msk or \.edf or \.npy"):
        OnlineConfig(**{**config.__dict__, "eig1m_mask": str(image)}).validate()
    with pytest.raises(ValueError, match="ZMQ endpoint must look like"):
        OnlineConfig(**{**config.__dict__, "saxs_endpoint": "164.54.169.92:5551"}).validate()


def test_validate_catches_pair_mixups_and_folder_settings(tmp_path: Path) -> None:
    config = _pair(tmp_path)
    with pytest.raises(ValueError, match="same PONI file"):
        OnlineConfig(**{**config.__dict__, "eig1m_poni": config.pil300k_poni}).validate()
    with pytest.raises(ValueError, match="same mask file"):
        OnlineConfig(**{**config.__dict__, "eig1m_mask": config.pil300k_mask}).validate()
    shared = {**config.__dict__, "waxs_endpoint": config.saxs_endpoint}
    OnlineConfig(**shared).validate()  # one shared endpoint is fine when the names differ
    with pytest.raises(ValueError, match="names must differ"):
        OnlineConfig(**{**shared, "waxs_detector_name": "Pil300K"}).validate()
    with pytest.raises(ValueError, match="both folders"):
        OnlineConfig(**{**config.__dict__, "remote_path_prefix": "/home/data"}).validate()
    with pytest.raises(ValueError, match="Linux path"):
        OnlineConfig(**{**config.__dict__, "remote_path_prefix": "Y:\\data", "local_path_prefix": "Y:/"}).validate()
    with pytest.raises(ValueError, match="HDF5 dataset is empty"):
        OnlineConfig(**{**config.__dict__, "dataset_path": " "}).validate()

    unreachable = OnlineConfig(**{**config.__dict__, "remote_path_prefix": "/home/data",
                                  "local_path_prefix": str(tmp_path / "not_mapped")})
    unreachable.validate()
    assert "cannot be reached" in unreachable.warnings()[0]
    assert config.warnings() == []


# ---- calibration and raw-file checks -----------------------------------------------

def test_calibration_check_finds_a_swapped_mask_or_poni(tmp_path: Path) -> None:
    pil_poni = _poni(tmp_path / "saxs.poni", "Pilatus300k")
    eig_poni = _poni(tmp_path / "waxs.poni", "Eiger1M")
    good = check_calibration(DetectorSetup("Pil300K", "tcp://h:1", "Pil300K", pil_poni, _mask(tmp_path / "m.npy", PIL_SHAPE), "SPD"))
    assert good.errors == [] and good.warnings == [] and good.mask_shape == PIL_SHAPE

    swapped = check_calibration(DetectorSetup("Eig1M", "tcp://h:1", "Eig1M", eig_poni, str(tmp_path / "m.npy"), "WPD"))
    assert "other detector's mask" in swapped.errors[0]
    wrong_poni = check_calibration(DetectorSetup("Eig1M", "tcp://h:1", "Eig1M", pil_poni, str(tmp_path / "m.npy"), "WPD"))
    assert wrong_poni.errors == [] and "other detector's PONI" in wrong_poni.warnings[0]
    hidden = check_calibration(DetectorSetup("Pil300K", "tcp://h:1", "Pil300K", pil_poni, _mask(tmp_path / "all.npy", PIL_SHAPE, 1), "SPD"))
    assert "hides every pixel" in hidden.errors[0]
    broken = tmp_path / "broken.poni"
    broken.write_text("not a poni", encoding="utf-8")
    unreadable = check_calibration(DetectorSetup("Pil300K", "tcp://h:1", "Pil300K", str(broken), str(tmp_path / "m.npy"), "SPD"))
    assert unreadable.errors  # reported, not raised


def test_raw_file_check_reports_monitor_names_and_frame_size(tmp_path: Path) -> None:
    setup = DetectorSetup("Pil300K", "tcp://h:1", "Pil300K", _poni(tmp_path / "saxs.poni", "Pilatus300k"),
                          _mask(tmp_path / "m.npy", PIL_SHAPE), "SPDS")
    raw = _raw(tmp_path / "raw" / "S_0001_0001.h5", PIL_SHAPE, {"SPD_Sens": 2.0, "SPD": 120.0, "Mono_Energy": 11.9, "Monitor": 5.0})
    result = check_raw_file(setup, raw, "entry/data/data")
    assert "monitor SPDS is not in" in result.errors[0]
    assert result.monitor_candidates[:2] == ["Monitor", "SPD"]  # count-like names first, gain settings later
    assert "FilePath" not in result.monitor_candidates and "SPD_Sens" in result.monitor_candidates

    fixed = DetectorSetup(**{**setup.__dict__, "monitor_key": "SPD"})
    passed = check_raw_file(fixed, raw, "entry/data/data")
    assert passed.errors == [] and any("SPD = 120" in note for note in passed.notes)
    other = _raw(tmp_path / "raw" / "waxs.h5", (100, 80), {"SPD": 1.0})
    assert "frame is 100\u00d780 but the mask is 619\u00d7487" in check_raw_file(fixed, other, "entry/data/data").errors[0]
    assert "has no dataset" in check_raw_file(fixed, raw, "entry/data/image").errors[0]


# ---- window -------------------------------------------------------------------------

@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _app()
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "online_reducer_settings.json")
    monkeypatch.setattr(app_module, "legacy_settings_file", lambda _name: tmp_path / "none.json")
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    win = app_module.MainWindow()
    win._suppress_dialogs = True
    yield win
    win.deleteLater()
    QtCore.QCoreApplication.processEvents()


def test_browse_offers_only_poni_or_mask_files(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    chosen = _poni(tmp_path / "saxs.poni", "Pilatus300k")

    def fake_dialog(_parent, _title, start, file_filter):
        seen.append((start, file_filter))
        return chosen, file_filter

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", fake_dialog)
    window.setup_action.setChecked(True)
    poni_button = window.pil_poni.parentWidget().findChild(QtWidgets.QPushButton)
    poni_button.click()
    assert seen[-1][1] == PONI_FILTER and window.pil_poni.text() == chosen
    window.eig_mask.parentWidget().findChild(QtWidgets.QPushButton).click()
    # The mask dialog opens next to the PONI already chosen.
    assert seen[-1] == (str(tmp_path), MASK_FILTER)

    labels = [window.run_group.layout().itemAt(i).widget() for i in range(window.run_group.layout().count())]
    assert not any(isinstance(w, QtWidgets.QLabel) and w.text() == "Fallback title" for w in labels)


def test_fields_are_marked_while_unusable(window, tmp_path: Path) -> None:
    wrong = tmp_path / "saxs.txt"
    wrong.write_text("x", encoding="utf-8")
    window.pil_poni.setText(str(wrong))
    assert "border" in window.pil_poni.styleSheet() and ".poni" in window.pil_poni.toolTip()
    window.pil_poni.setText(f'"{_poni(tmp_path / "saxs.poni", "Pilatus300k")}"')  # pasted with quotes
    assert window.pil_poni.styleSheet() == ""
    assert window._config_from_ui().pil300k_poni == str(tmp_path / "saxs.poni")
    window.saxs_endpoint.setText("164.54.169.92:5551")
    assert "border" in window.saxs_endpoint.styleSheet()
    window.saxs_endpoint.setText("tcp://164.54.169.92:5551")
    assert window.saxs_endpoint.styleSheet() == ""
    assert window.ready_timeout.minimum() >= 0.5


def test_monitor_is_a_drop_down_filled_from_a_raw_file(window, tmp_path: Path) -> None:
    assert isinstance(window.pil_monitor, app_module.MonitorCombo)
    assert window.pil_monitor.findText("SPD") >= 0 and window.eig_monitor.findText("WPD") >= 0
    window.pil_poni.setText(_poni(tmp_path / "saxs.poni", "Pilatus300k"))
    window.pil_mask.setText(_mask(tmp_path / "saxs.npy", PIL_SHAPE))
    window.pil_monitor.setText("SPDS")
    raw = _raw(tmp_path / "raw" / "S_0001_0001.h5", PIL_SHAPE, {"SPD": 100.0, "Beam_Current": 101.0})
    window.test_with_raw_file(window._pair_setup("Pil300K"), window.pil_monitor, raw)
    assert window.last_test_result.errors and window.pil_monitor.text() == "SPDS"  # the typed value is kept
    assert [window.pil_monitor.itemText(i) for i in range(window.pil_monitor.count())] == ["Beam_Current", "SPD"]
    window.pil_monitor.setText("SPD")
    window.test_with_raw_file(window._pair_setup("Pil300K"), window.pil_monitor, raw)
    assert window.last_test_result.errors == []

    window.detector_mode.setCurrentIndex(window.detector_mode.findData(MODE_SINGLE))
    window.single_detector.setCurrentIndex(window.single_detector.findData("Pil300K"))
    assert window.single_monitor.findText("SPDS") >= 0


def test_save_is_refused_for_a_swapped_mask(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    messages = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda _parent, title, text, *a: messages.append(text))
    config = _pair(tmp_path)
    window.detector_mode.setCurrentIndex(window.detector_mode.findData(MODE_SAXS_WAXS))
    for edit, value in ((window.saxs_endpoint, config.saxs_endpoint), (window.waxs_endpoint, config.waxs_endpoint),
                        (window.pil_poni, config.pil300k_poni), (window.pil_mask, config.pil300k_mask),
                        (window.eig_poni, _poni(tmp_path / "eig.poni", "Eiger1M")), (window.eig_mask, config.eig1m_mask),
                        (window.pil_monitor, "SPD"), (window.eig_monitor, "WPD")):
        edit.setText(value)
    window.apply_setup_and_hide()
    assert messages and "other detector's mask" in messages[-1]
    assert not app_module.SETTINGS_PATH.exists()

    window.eig_poni.setText(config.eig1m_poni)
    window.apply_setup_and_hide()
    assert app_module.SETTINGS_PATH.exists() and len(messages) == 1
