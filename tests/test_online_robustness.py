"""Online reducer robustness: one name per file, saving survives a busy file, clean stops."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py

from aswaxs_live.app.qt import QtCore

from aswaxs_live.reduction import frame_curves
from aswaxs_live.tools.online_reducer.engine import OnlineReductionEngine
from aswaxs_live.tools.online_reducer.session import HistoryIndex, file_key, find_plan_files
from aswaxs_live.tools.online_reducer.zmq_receiver import ZmqReceiver, _resource_hdf5_text

from test_online_history import _app, _config, _live_session, _raw, _run_plan


def test_one_key_per_file_however_it_is_spelled(tmp_path: Path) -> None:
    path = tmp_path / "Extracted" / "A_frames_1d.h5"
    assert file_key(str(path)) == file_key(str(path).replace("\\", "/"))
    if os.name == "nt":
        assert file_key(str(path).upper()) == file_key(str(path))

    history = HistoryIndex(tmp_path / "history.json")
    assert history.add([str(path)])
    assert not history.add([str(path).replace("\\", "/")])
    assert history.paths == [str(path)] and str(path).replace("\\", "/") in history
    history.remove({str(path).replace("\\", "/")})
    assert history.paths == []


def test_unreadable_history_is_kept_aside_not_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "history.json"
    target.write_text('{"frames_1d_files": ["a_frames_1d.h5", ', encoding="utf-8")  # cut off mid-write
    history = HistoryIndex(target)
    assert history.paths == []
    assert (tmp_path / "history.json.unreadable").read_text(encoding="utf-8").startswith('{"frames_1d_files"')
    history.add(["b_frames_1d.h5"])
    assert json.loads(target.read_text(encoding="utf-8")) == {"frames_1d_files": ["b_frames_1d.h5"]}
    assert not (tmp_path / "history.json.tmp").exists()


def test_live_file_is_listed_once_when_its_folder_is_added(tmp_path: Path) -> None:
    _app()
    engine, workspace, errors = _live_session(tmp_path, tmp_path / "history.json")
    for detector in ("Pil300K", "Eig1M"):
        engine.reset_detector(detector, "7")
    for number in (1, 2):
        for detector in ("Pil300K", "Eig1M"):
            engine.process_file(detector, str(_raw(tmp_path, 7, number, detector)).replace("\\", "/"), None)
    # The plan is still running; the user adds the Extracted folder, which holds its live files.
    workspace.load_history(folder=str(tmp_path), background=False)
    assert len(workspace.store.records) == 4 and errors == []
    assert len(workspace.history.paths) == 2
    for detector in ("Pil300K", "Eig1M"):
        engine.finalize_plan(detector, "7")
    assert len(find_plan_files(tmp_path)) == 2


def test_a_failed_append_costs_one_row_not_the_plan(tmp_path: Path, monkeypatch) -> None:
    _app()
    engine, workspace, errors = _live_session(tmp_path, tmp_path / "history.json")
    original = frame_curves.FrameCurveWriter.append
    calls = {"n": 0}

    def flaky(self, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # the file is busy once (e.g. opened by another program)
            raise OSError("Unable to open file (file is already open for read-only)")
        return original(self, **kwargs)

    monkeypatch.setattr(frame_curves.FrameCurveWriter, "append", flaky)
    engine.reset_detector("Pil300K", "8")
    for number in (1, 2, 3):
        engine.process_file("Pil300K", str(_raw(tmp_path, 8, number, "Pil300K")), None)
    engine.finalize_plan("Pil300K", "8")
    assert len(errors) == 1 and "not saved" in errors[0]
    (saved,) = find_plan_files(tmp_path)
    with h5py.File(saved, "r") as handle:
        rows = handle[frame_curves.FRAME_CURVES_GROUP]["source_path"].shape[0]
        assert rows == 2
        assert "entry/task" in handle  # the task record is still written


def test_documents_queued_after_stop_open_no_plan(tmp_path: Path) -> None:
    _app()
    engine, workspace, _errors = _live_session(tmp_path, tmp_path / "history.json")
    _run_plan(engine, tmp_path, 9, 1)
    resets = []
    engine.detector_reset.connect(lambda detector, scan: resets.append((detector, scan)))
    engine.shutdown()
    engine.reset_detector("Pil300K", "10")
    engine.finalize_plan("Pil300K", "10")
    assert resets == [] and engine._plans == {}


def test_resource_paths_are_translated_on_windows_too() -> None:
    doc = {"spec": "AD_HDF5", "root": "/home/chem_epics/chemmat-c51/data", "resource_path": "ASWAXS/A/Pil300K/x.h5"}
    text = _resource_hdf5_text(doc)
    assert text == "/home/chem_epics/chemmat-c51/data/ASWAXS/A/Pil300K/x.h5"
    receiver = ZmqReceiver({"Pil300K": "tcp://127.0.0.1:1"}, remote_path_prefix="/home/chem_epics/chemmat-c51/data",
                           local_path_prefix="Y:/")
    assert receiver._apply_path_prefix(text) == Path("Y:/ASWAXS/A/Pil300K/x.h5")


def test_a_refused_endpoint_ends_the_listener() -> None:
    _app()
    receiver = ZmqReceiver({"Pil300K": "tcp://localhost"})  # no port: connect() raises
    events = []
    receiver.error.connect(events.append)
    receiver.stopped.connect(lambda: events.append("stopped"))
    worker = threading.Thread(target=receiver.run, daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive(), "context.term() hung on the socket that failed to connect"
    QtCore.QCoreApplication.processEvents()  # signals from the worker thread are queued here
    assert events[-1] == "stopped" and "ZMQ listener stopped" in events[0]
