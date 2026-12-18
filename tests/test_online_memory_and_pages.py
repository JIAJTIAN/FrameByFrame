"""6.21.1: a long online plan keeps only the newest curves in RAM; batched event pages are reduced."""

import json
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import zmq

from aswaxs_live.app.qt import QtCore, QtWidgets
from aswaxs_live.reduction.frame_curves import CalibrationFingerprint, FrameCurveWriter, curve_file_lock
from aswaxs_live.tools.online_reducer import workspace as workspace_module
from aswaxs_live.tools.online_reducer.session import OnlineCurveStore
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace
from aswaxs_live.tools.online_reducer.zmq_receiver import ZmqReceiver, unpack_event_page

from test_online_history import _live_session, _run_plan


NPT = 20
_APP = None


def _app() -> QtWidgets.QApplication:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def _fingerprint() -> CalibrationFingerprint:
    return CalibrationFingerprint("0" * 64, "0" * 64, NPT, "q_A^-1", "SPDS", "entry/data/data")


def _store_with_saved_curves(tmp_path: Path, detector: str, count: int, store: OnlineCurveStore | None = None):
    """*count* curves of *detector* written to a real frames_1d file and added to a store."""
    store = store or OnlineCurveStore()
    writer = FrameCurveWriter(tmp_path / f"{detector}_frames_1d.h5", _fingerprint())
    q = np.linspace(0.01, 0.5, NPT)
    for number in range(count):
        intensity = np.full(NPT, 10.0 + number, dtype=np.float32)
        sigma = np.full(NPT, 1.0, dtype=np.float32)
        writer.append(
            source_path=f"{detector}_{number:04d}.h5", source_size=100, raw_energy_kev=12.0, energy_kev=12.0,
            monitor_value=2.0, q=q, intensity=intensity, sigma=sigma, image_shape=(32, 32),
        )
        store.add_payload({
            "detector": detector, "energy_index": 1, "sequence_index": number + 1, "group_index": 1,
            "frame_index": number + 1, "monitor_value": 2.0, "source_path": f"{detector}_{number:04d}.h5",
            "scan_id": "9", "q": q, "intensity": intensity / 2.0, "sigma": sigma / 2.0,
            "frames_1d_path": str(writer.path), "frames_1d_row": writer.rows - 1,
        })
    return store, writer


def test_trim_keeps_only_the_newest_curves_per_detector_and_reads_the_rest_back(tmp_path: Path) -> None:
    store, _ = _store_with_saved_curves(tmp_path, "Pil300K", 10)
    _store_with_saved_curves(tmp_path, "Eig1M", 4, store)
    unsaved = store.add_payload({  # a row whose write failed has no copy on disk: it must stay
        "detector": "Pil300K", "energy_index": 1, "sequence_index": 99, "group_index": 1, "frame_index": 1,
        "source_path": "unsaved.h5", "q": np.linspace(0.01, 0.5, NPT), "intensity": np.ones(NPT), "sigma": np.ones(NPT),
    })
    first = 0  # the oldest Pil300K curve, kept because it is on screen

    released = store.trim_loaded(limit=3, keep={first})

    pil = [i for i, r in enumerate(store.records) if r.detector == "Pil300K" and r.on_disk]
    assert released == (10 - 3 - 1) + (4 - 3)
    assert [store.records[i].loaded for i in pil] == [True] + [False] * 6 + [True] * 3
    eig = [r for r in store.records if r.detector == "Eig1M"]
    assert [r.loaded for r in eig] == [False, True, True, True]  # 4 > 3: newest 3 kept
    assert unsaved.loaded

    store.ensure_loaded(pil)  # read back = what the engine showed live (I / monitor)
    for number, index in enumerate(pil):
        np.testing.assert_allclose(store.records[index].intensity, (10.0 + number) / 2.0)


def test_writer_waits_while_the_window_reads_the_same_live_file(tmp_path: Path) -> None:
    store, writer = _store_with_saved_curves(tmp_path, "Pil300K", 2)
    done = threading.Event()

    def append() -> None:
        writer.append(
            source_path="late.h5", source_size=1, raw_energy_kev=12.0, energy_kev=12.0, monitor_value=1.0,
            q=np.linspace(0.01, 0.5, NPT), intensity=np.ones(NPT), sigma=np.ones(NPT), image_shape=(32, 32),
        )
        done.set()

    with curve_file_lock(str(writer.path).replace("\\", "/")):  # another spelling, same lock
        worker = threading.Thread(target=append)
        worker.start()
        time.sleep(0.2)
        assert not done.is_set()  # no append while a reader holds the file
    worker.join(5)
    assert done.is_set() and writer.rows == 3


def test_a_long_live_plan_keeps_ram_bounded(tmp_path: Path, monkeypatch) -> None:
    _app()
    monkeypatch.setattr(workspace_module, "TRIM_EVERY", 4)
    monkeypatch.setattr(OnlineCurveStore.trim_loaded, "__defaults__", (3, frozenset()))
    engine, workspace, errors = _live_session(tmp_path, tmp_path / "history.json")
    _run_plan(engine, tmp_path, 150, 12)

    assert not errors
    records = workspace.store.records
    assert len(records) == 24
    # Trimmed every 4 curves to the newest 3 per detector (+ up to 4 added since the last trim).
    assert workspace.store.loaded_count() <= 2 * 3 + 4
    assert records[-1].loaded

    workspace.curve_tree.clearSelection()
    workspace.curve_tree.topLevelItem(0).setSelected(True)  # the whole live plan
    workspace.plot_selected(user=True)
    assert len(workspace.curve_axis.get_lines()) == 24  # older curves read back from the live file

    workspace.curve_tree.clearSelection()
    workspace.file_rows()[-1].setSelected(True)
    workspace.plot_selected(user=True)
    # The 24 curves read back for the previous plot went back to disk.
    assert workspace.store.loaded_count() <= 2 * 3 + 2


def test_unpack_event_page_gives_one_event_per_frame() -> None:
    page = {
        "descriptor": "d-1",
        "seq_num": [4, 5],
        "time": [1.0, 2.0],
        "uid": ["u4", "u5"],
        "data": {"Pil300K_hdf1_full_file_name": ["/data/S_0004.h5", "/data/S_0005.h5"], "Mono_Energy": [12.0, 12.1]},
        "timestamps": {"Pil300K_hdf1_full_file_name": [1.0, 2.0], "Mono_Energy": [1.0, 2.0]},
        "filled": {"Pil300K_image": [False, False]},
    }

    events = unpack_event_page(page)

    assert [e["seq_num"] for e in events] == [4, 5]
    assert [e["uid"] for e in events] == ["u4", "u5"]
    assert events[1]["data"] == {"Pil300K_hdf1_full_file_name": "/data/S_0005.h5", "Mono_Energy": 12.1}
    assert events[0]["descriptor"] == "d-1"
    assert events[0]["filled"] == {"Pil300K_image": False}
    assert unpack_event_page({"data": {}}) == []


def test_receiver_reduces_every_frame_of_an_event_page() -> None:
    app = _app()
    context = zmq.Context.instance()
    pub = context.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    endpoint = f"tcp://127.0.0.1:{pub.bind_to_random_port('tcp://127.0.0.1')}"
    page = ["event_page", {
        "seq_num": [1, 2, 3],
        "data": {"Pil300K_Sim_hdf1_full_file_name": [f"/home/server/data/S_0011_{n:04d}.h5" for n in (1, 2, 3)]},
        "timestamps": {"Pil300K_Sim_hdf1_full_file_name": [1.0, 2.0, 3.0]},
    }]

    def publish() -> None:
        time.sleep(0.4)
        pub.send_multipart([json.dumps(page).encode()])

    received: list[tuple] = []
    errors: list[str] = []
    receiver = ZmqReceiver({"Pil300K": endpoint}, bluesky_names={"Pil300K": "Pil300K_Sim"})
    thread = QtCore.QThread()
    receiver.moveToThread(thread)
    thread.started.connect(receiver.run)
    receiver.image_received.connect(lambda det, path, doc: received.append((det, path, doc)))
    receiver.error.connect(errors.append)
    thread.start()
    threading.Thread(target=publish, daemon=True).start()
    deadline = time.monotonic() + 3.0
    while len(received) < 3 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    receiver.stop()
    thread.quit()
    thread.wait(2000)
    pub.close(0)

    assert not errors
    assert [Path(path).name for _, path, _ in received] == [f"S_0011_{n:04d}.h5" for n in (1, 2, 3)]
    assert received[2][2]["seq_num"] == 3
