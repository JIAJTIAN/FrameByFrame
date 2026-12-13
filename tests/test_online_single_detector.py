"""Online reducer with one detector: settings, receiver, engine, workspace and window."""

import json
import os
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
import pytest
import zmq
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.reduction.frame_curves import FRAME_CURVES_GROUP
from aswaxs_live.tools.online_reducer import app as app_module
from aswaxs_live.tools.online_reducer.config import MODE_SAXS_WAXS, MODE_SINGLE, OnlineConfig
from aswaxs_live.tools.online_reducer.engine import OnlineReductionEngine, online_task_summary
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace
from aswaxs_live.tools.online_reducer.zmq_receiver import ZmqReceiver, _shares_endpoint


SHAPE = (32, 32)
_APP = None


def _app() -> QtWidgets.QApplication:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def _calibration_files(tmp_path: Path) -> tuple[str, str]:
    poni = tmp_path / "cal" / "waxs.poni"
    mask = tmp_path / "cal" / "waxs_mask.npy"
    poni.parent.mkdir(exist_ok=True)
    AzimuthalIntegrator(dist=0.2, poni1=0.0016, poni2=0.0016, pixel1=0.0001, pixel2=0.0001).save(str(poni))
    np.save(mask, np.zeros(SHAPE, dtype=np.uint8))
    return str(poni), str(mask)


def _single_waxs(tmp_path: Path) -> OnlineConfig:
    """Only WAXS calibrated; the SAXS + WAXS fields are left empty, as on a WAXS-only day."""
    poni, mask = _calibration_files(tmp_path)
    return OnlineConfig(
        detector_mode=MODE_SINGLE, single_detector="Eig1M", single_endpoint="tcp://127.0.0.1:5552",
        single_poni=poni, single_mask=mask, single_monitor_key="WPDS", npt=50, file_ready_timeout_seconds=0.2,
    )


def _raw(tmp_path: Path, number: int, detector: str = "Eig1M") -> Path:
    path = tmp_path / "Beamtime" / "Sample_A" / detector / f"Sample_A_S_0007_{number:04d}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("entry/data/data", data=np.random.default_rng(number).poisson(50, SHAPE).astype(np.float32))
        nd = handle.create_group("entry/instrument/NDAttributes")
        nd.create_dataset("Mono_Energy", data=12.0)
        nd.create_dataset("SPDS", data=100.0 + number)
        nd.create_dataset("WPDS", data=200.0 + number)
    return path


# ---- settings ---------------------------------------------------------------

def test_single_mode_needs_only_its_own_calibration(tmp_path: Path) -> None:
    config = _single_waxs(tmp_path)
    config.validate()  # SAXS + WAXS PONI/mask fields are empty and that is fine

    assert config.detector_keys() == ("Eig1M",)
    setup = config.detector_setup("Eig1M")
    assert (setup.endpoint, setup.bluesky_name, setup.monitor_key) == (config.single_endpoint, "Eig1M", "WPDS")
    with pytest.raises(KeyError):
        config.detector_setup("Pil300K")
    with pytest.raises(ValueError, match="endpoint is empty"):
        OnlineConfig(detector_mode=MODE_SINGLE, single_poni=config.single_poni, single_mask=config.single_mask).validate()

    paired = OnlineConfig(detector_mode=MODE_SAXS_WAXS, eig1m_poni=config.single_poni, eig1m_mask=config.single_mask)
    with pytest.raises(ValueError, match="SAXS \\(Pil300K\\) PONI"):
        paired.validate()
    assert paired.detector_keys() == ("Pil300K", "Eig1M")


def test_single_settings_are_saved_apart_from_the_pair(tmp_path: Path) -> None:
    config = _single_waxs(tmp_path)
    config.eig1m_poni = "pair_waxs.poni"
    path = tmp_path / "settings.json"
    config.save(path)

    loaded = OnlineConfig.load(path)
    assert loaded.detector_mode == MODE_SINGLE
    assert loaded.single_poni == config.single_poni
    assert loaded.eig1m_poni == "pair_waxs.poni"

    old = tmp_path / "old.json"  # settings written before the mode existed
    old.write_text(json.dumps({"pil300k_poni": "a.poni", "eig1m_poni": "b.poni"}), encoding="utf-8")
    assert OnlineConfig.load(old).detector_mode == MODE_SAXS_WAXS


# ---- receiver ---------------------------------------------------------------

def test_one_socket_filters_resources_like_a_shared_endpoint() -> None:
    # One socket carries the whole run's document stream, like a shared endpoint.
    assert _shares_endpoint({"a": "tcp://x:1"})
    assert _shares_endpoint({"a": "tcp://x:1", "b": "tcp://x:1"})
    assert not _shares_endpoint({"a": "tcp://x:1", "b": "tcp://x:2"})



def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_single_detector_takes_frames_from_events_not_from_a_resource_document() -> None:
    """Local PUB socket, beamline document order: the run's resource document is not an extra frame.

    The frame paths come from each event's <name>_hdf1_full_file_name. A resource
    document on the same stream (beamline name without the detector token) used to
    be taken as one more file in single mode and always showed as 'failed'.
    """
    _app()
    endpoint = f"tcp://127.0.0.1:{_free_port()}"
    context = zmq.Context.instance()
    publisher = context.socket(zmq.PUB)
    publisher.bind(endpoint)
    receiver = ZmqReceiver({"Eig1M": endpoint}, bluesky_names={"Eig1M": "Eig1M"})
    received: list[str] = []
    started: list[str] = []
    receiver.image_received.connect(lambda _det, path, _doc: received.append(path))
    receiver.plan_started.connect(lambda _det, scan: started.append(scan))
    thread = threading.Thread(target=receiver.run, daemon=True)
    thread.start()
    folder = "/data/ASWAXS/User/P5W30/Eig1M"
    frames = [f"{folder}/P5W30_S_0140_{n:04d}.h5" for n in (1, 2, 3)]

    def send(doc_type: str, body: dict) -> None:
        publisher.send_multipart([b"", json.dumps([doc_type, body]).encode()])

    def pump(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QtCore.QCoreApplication.processEvents()  # cross-thread signals may be queued
            time.sleep(0.02)

    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not started:  # wait out the PUB/SUB slow joiner
            send("start", {"scan_id": 140, "plan_name": "count_w_time", "detectors": ["Eig1M"]})
            pump(0.1)
        send("resource", {"spec": "AD_HDF5", "resource_path": f"{folder}/P5W30_S_0140_000000.h5",
                          "path_semantics": "absolute", "root": ""})
        for path in frames:
            send("event", {"data": {"Eig1M_hdf1_full_file_name": path, "Eig1M_stats1_total": 1.0}})
        send("stop", {"exit_status": "success"})
        pump(0.5)
    finally:
        receiver.stop()
        thread.join(3.0)
        publisher.close(0)

    assert started
    assert [Path(path).as_posix() for path in received] == frames


# ---- engine -----------------------------------------------------------------

def test_engine_reduces_with_the_single_detector_settings(tmp_path: Path) -> None:
    config = _single_waxs(tmp_path)
    engine = OnlineReductionEngine(config)
    errors: list[str] = []
    curves: list[dict] = []
    engine.error.connect(errors.append)
    engine.curve_ready.connect(curves.append)
    engine.initialize()
    engine.reset_detector("Eig1M", "7")
    for number in (1, 2):
        engine.process_file("Eig1M", str(_raw(tmp_path, number)), None)
    engine.process_file("Pil300K", str(_raw(tmp_path, 1, detector="Pil300K")), None)
    engine.shutdown()

    assert len(curves) == 2 and {curve["detector"] for curve in curves} == {"Eig1M"}
    assert [curve["monitor_value"] for curve in curves] == [201.0, 202.0]  # WPDS, the single monitor
    assert len(errors) == 1 and "Pil300K" in errors[0] and "not reduced in this detector mode" in errors[0]
    written = list((tmp_path / "Beamtime" / "Extracted").rglob("*_frames_1d.h5"))
    assert [path.name for path in written] == ["Sample_A_S7_Eig1M_frames_1d.h5"]
    with h5py.File(written[0], "r") as handle:
        assert handle[FRAME_CURVES_GROUP]["monitor_value"].shape == (2,)

    now = datetime.now(timezone.utc)
    summary = online_task_summary(config, "Sample_A", "7", ("Eig1M",), 2, now, now)
    assert summary["detector_mode"] == "eig1m"
    assert summary["calibration"]["eig1m_poni"] == config.single_poni
    assert summary["calibration"]["eig1m_monitor_key"] == "WPDS"
    assert summary["calibration"]["pil300k_poni"] == ""
    assert summary["acquisition"]["online_detector_mode"] == MODE_SINGLE
    assert "saxs_endpoint" not in summary["acquisition"]


# ---- workspace and window ---------------------------------------------------

def _payload(detector: str, number: int) -> dict:
    q = np.geomspace(0.2, 3.0, 40)
    return {
        "detector": detector, "experiment_title": "P5W30", "sequence_index": number, "energy_index": 1,
        "group_index": number, "frame_index": 1,
        "source_path": f"/data/ASWAXS/User/P5W30/{detector}/P5W30_S_0140_{number:04d}.h5",
        "q": q, "intensity": 1.0 / q, "sigma": 0.01 / q,
    }


def test_single_detector_workspace_plots_each_curve_at_once() -> None:
    _app()
    workspace = OnlineAnalysisWorkspace()
    workspace.set_detectors(("Eig1M",))

    workspace.add_curve(_payload("Eig1M", 1))
    workspace.flush_display()
    assert [line.get_label() for line in workspace.curve_axis.get_lines()] == ["Eig1M | P5W30_S_0140_0001.h5"]
    workspace.add_curve(_payload("Eig1M", 2))
    workspace.flush_display()
    assert [line.get_label() for line in workspace.curve_axis.get_lines()] == ["Eig1M | P5W30_S_0140_0002.h5"]

    assert workspace.curve_tree.isColumnHidden(1) and not workspace.curve_tree.isColumnHidden(2)
    assert workspace.qc_buttons["Pil300K"].isHidden() and not workspace.qc_buttons["Eig1M"].isHidden()
    assert len(workspace.image_figure.axes) == 1 and list(workspace.image_views["Eig1M"])
    assert workspace.image_views["Pil300K"] == []
    workspace.update_detector_image("Eig1M", np.ones(SHAPE), {"source_path": "x/Eig1M/a.h5"})
    workspace.tabs.setCurrentIndex(1)
    workspace.flush_display()
    assert "Eig1M" in workspace._image_artists

    workspace.set_detectors(("Pil300K", "Eig1M"))  # back to the pair: two panels, both columns
    assert len(workspace.image_figure.axes) == 2
    # Switching mode only changes the columns; the listed curves stay.
    assert not workspace.curve_tree.isColumnHidden(1) and len(workspace.store.records) == 2


def test_window_switches_mode_and_keeps_each_modes_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _app()
    settings = tmp_path / "online_reducer_settings.json"
    poni, mask = _calibration_files(tmp_path)
    OnlineConfig(eig1m_poni=poni, eig1m_mask=mask, waxs_endpoint="tcp://waxs:5552", pil300k_poni="saxs.poni").save(settings)
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app_module, "legacy_settings_file", lambda _name: tmp_path / "none.json")
    window = app_module.MainWindow()
    try:
        window.setup_action.setChecked(True)
        assert window.detector_mode.currentData() == MODE_SAXS_WAXS
        assert window.pair_group.isVisibleTo(window) and not window.single_group.isVisibleTo(window)

        window.detector_mode.setCurrentIndex(window.detector_mode.findData(MODE_SINGLE))
        assert window.single_group.isVisibleTo(window) and not window.pair_group.isVisibleTo(window)
        # Stopped and empty: the curve table and status strip follow the choice at once.
        assert window.analysis_workspace.detectors == ("Eig1M",)
        assert window.progress_labels["Pil300K"].isHidden()
        # Empty single fields are filled from the chosen detector's pair settings (WAXS by default).
        assert window.single_detector.currentData() == "Eig1M"
        assert (window.single_poni.text(), window.single_endpoint.text(), window.single_monitor.text()) == (
            poni, "tcp://waxs:5552", "WPDS")

        # Switching to SAXS replaces the copied WAXS values, keeps a value typed by hand.
        window.single_mask.setText(str(tmp_path / "my_mask.npy"))
        window.single_detector.setCurrentIndex(window.single_detector.findData("Pil300K"))
        assert window.single_poni.text() == "saxs.poni"
        assert window.single_monitor.text() == "SPDS"
        assert window.single_mask.text() == str(tmp_path / "my_mask.npy")
        window.single_detector.setCurrentIndex(window.single_detector.findData("Eig1M"))
        window.single_mask.setText(mask)

        config = window._config_from_ui()
        config.validate()  # only WAXS is calibrated, and single mode needs nothing else
        assert config.detector_keys() == ("Eig1M",) and config.pil300k_poni == "saxs.poni"
        window.apply_setup_and_hide()
        assert OnlineConfig.load(settings).detector_mode == MODE_SINGLE

        window._show_detectors(config.detector_keys())
        assert window.progress_labels["Pil300K"].isHidden() and not window.progress_labels["Eig1M"].isHidden()
        assert window.analysis_workspace.detectors == ("Eig1M",)
    finally:
        window.deleteLater()
        QtCore.QCoreApplication.processEvents()
