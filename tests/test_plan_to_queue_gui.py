"""Finished online plan -> dashboard queue (6.26.0): real offscreen dashboard + viewer, no network.

The receiver's signals are replaced by calling the viewer slots they are connected to, with
real raw-file lists on disk (empty .h5 files: they are only listed, never opened).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from aswaxs_live.app import dashboard
from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.tools.online_reducer import app as reducer_app
from aswaxs_live.tools.online_reducer.zmq_receiver import stop_document_info

SAMPLE = "FC_Test"
HEADER = "name,s_x,s_y,s_z,role,layout,group,solvent_group,note\n"


@pytest.fixture()
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dashboard(tmp_path: Path, monkeypatch) -> dashboard.DashboardWindow:
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    monkeypatch.setattr(reducer_app, "SETTINGS_PATH", tmp_path / "online.json")
    return dashboard.DashboardWindow()


def _raw(tmp_path: Path, count: int = 12) -> dict[str, list[str]]:
    root = tmp_path / "Exp" / SAMPLE
    files = {}
    for detector in ("Pil300K", "Eig1M"):
        (root / detector).mkdir(parents=True, exist_ok=True)
        files[detector] = []
        for number in range(1, count + 1):
            path = root / detector / f"{SAMPLE}_S_0039_{number:04d}.h5"
            path.write_bytes(b"")
            files[detector].append(str(path))
    (tmp_path / "Exp" / "ASWAXS_FC_Positions.csv").write_text(
        HEADER
        + "GC,1.0,5.0,23.46,GC,freeform,,,\n"
        + "Water,2.0,5.0,23.46,Solvent,freeform,,,\n"
        + "s1,3.0,5.0,23.46,Sample,freeform,,Water,\n",
        encoding="utf-8",
    )
    return files


def _log_entry(run_uid: str = "uid-39") -> str:
    entry = {
        "timestamp": "2026-12-19T10:30:15", "uid": "p", "run_uids": [run_uid], "name": "aswaxs_energy_scan_new",
        "args": ["xtal_ene", "s_x", [1.0, 2.0, 3.0], "s_y", [5.0, 5.0, 5.0]],
        "kwargs": {"num_frame": 2, "md": {"sample_name": SAMPLE, "scan_num": 39}},
        "exit_status": "success", "duration_s": 10.0, "scan_num": 39,
    }
    return json.dumps(entry) + "\n"


def _run_plan(viewer, files: dict[str, list[str]], run_uid: str = "uid-39", status: str = "success") -> None:
    """What the receiver emits for one plan: start, every frame's file, stop (both detectors)."""
    for detector in files:
        viewer._plan_run_started(detector, "512", run_uid)
    for detector, paths in files.items():
        for path in paths:
            viewer._plan_file_received(detector, path, {})
    for detector in files:
        viewer._plan_run_stopped(detector, "512", {"exit_status": status, "run_uid": run_uid})


def _wait_for(condition, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_stop_document_info() -> None:
    info = stop_document_info({"exit_status": "abort", "run_start": "u1", "reason": "user", "num_events": {"primary": 3}})
    assert info == {"exit_status": "abort", "run_uid": "u1", "reason": "user", "num_events": {"primary": 3}}
    assert stop_document_info({})["exit_status"] == ""


def test_check_box_only_from_the_dashboard_and_remembered(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(reducer_app, "SETTINGS_PATH", tmp_path / "online.json")
    standalone = reducer_app.MainWindow()
    assert standalone.add_to_queue_check.isHidden()
    standalone.close()
    window = _dashboard(tmp_path, monkeypatch)
    viewer = window._show_viewer()
    assert not viewer.add_to_queue_check.isHidden()
    assert viewer.add_to_queue_check.isChecked()  # on by default
    assert viewer.add_to_queue_check.text() == "Add finished plans to the reduction queue"
    viewer.add_to_queue_check.setChecked(False)
    viewer.close()
    window.viewer_window = None
    again = window._show_viewer()
    assert not again.add_to_queue_check.isChecked()  # remembered


def test_finished_plan_becomes_one_needs_attention_task(qapp, tmp_path: Path, monkeypatch) -> None:
    files = _raw(tmp_path)
    (tmp_path / "Exp" / "plans_log.jsonl").write_text(_log_entry(), encoding="utf-8")
    window = _dashboard(tmp_path, monkeypatch)
    viewer = window._show_viewer()
    viewer.config.pil300k_poni = str(tmp_path / "saxs.poni")
    viewer.config.eig1m_poni = str(tmp_path / "waxs.poni")
    _run_plan(viewer, files)
    assert _wait_for(lambda: len(window.tasks) == 1)
    task = window.tasks[0]
    assert task.task_name == f"{SAMPLE}_S0039"
    assert task.status == "Needs Attention"
    assert (task.num_energies, task.num_groups, task.num_frames) == (2, 3, 2)
    assert len(task.pil300k_files) == len(task.eig1m_files) == 12
    assert task.pil300k_poni == str(tmp_path / "saxs.poni")
    assert [(p.output_name, p.sample_group, p.solvent_group) for p in task.asaxs_pairs] == [("s1", 3, 2)]
    lines = window._task_attention_lines(task)
    assert any("ASWAXS_FC_Positions.csv" in line for line in lines)
    assert any("Pil300K PONI missing" in line for line in lines)  # preflight problems are kept
    assert lines[-1].startswith("added automatically")
    assert json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))[0]["task_name"] == task.task_name
    # The same scan is never added twice.
    _run_plan(viewer, files)
    QtWidgets.QApplication.processEvents()
    assert len(window.tasks) == 1
    assert any("already in the queue" in message for message in window.log_messages)


def test_log_entry_written_after_the_stop_is_waited_for(qapp, tmp_path: Path, monkeypatch) -> None:
    files = _raw(tmp_path)
    window = _dashboard(tmp_path, monkeypatch)
    window.plan_log_poll_ms = 20
    window.plan_log_wait_seconds = 30
    viewer = window._show_viewer()
    _run_plan(viewer, files)
    assert not _wait_for(lambda: bool(window.tasks), 0.2)
    (tmp_path / "Exp" / "plans_log.jsonl").write_text(_log_entry(), encoding="utf-8")
    assert _wait_for(lambda: len(window.tasks) == 1)
    assert window.tasks[0].num_groups == 3


def test_no_log_entry_adds_the_task_anyway(qapp, tmp_path: Path, monkeypatch) -> None:
    files = _raw(tmp_path)
    window = _dashboard(tmp_path, monkeypatch)
    window.plan_log_poll_ms = 20
    window.plan_log_wait_seconds = 0.1
    viewer = window._show_viewer()
    _run_plan(viewer, files, status="fail")
    assert _wait_for(lambda: len(window.tasks) == 1)
    lines = window._task_attention_lines(window.tasks[0])
    assert lines[0].startswith("plan failed") and "12 Pil300K" in lines[0]
    assert any("plan log entry not found" in line for line in lines)


def test_check_box_off_adds_nothing(qapp, tmp_path: Path, monkeypatch) -> None:
    files = _raw(tmp_path)
    (tmp_path / "Exp" / "plans_log.jsonl").write_text(_log_entry(), encoding="utf-8")
    window = _dashboard(tmp_path, monkeypatch)
    viewer = window._show_viewer()
    viewer.add_to_queue_check.setChecked(False)
    _run_plan(viewer, files)
    assert not _wait_for(lambda: bool(window.tasks), 0.3)


def test_plan_without_detector_files_adds_nothing(qapp, tmp_path: Path, monkeypatch) -> None:
    window = _dashboard(tmp_path, monkeypatch)
    viewer = window._show_viewer()
    _run_plan(viewer, {"Pil300K": [], "Eig1M": []})
    assert not _wait_for(lambda: bool(window.tasks), 0.3)


def test_real_receiver_signals_reach_the_queue(qapp, tmp_path: Path, monkeypatch) -> None:
    """A real ZmqReceiver (never run: no socket) wired like Start does; its signals emitted directly."""
    from aswaxs_live.tools.online_reducer.zmq_receiver import ZmqReceiver

    files = _raw(tmp_path)
    (tmp_path / "Exp" / "plans_log.jsonl").write_text(_log_entry(), encoding="utf-8")
    window = _dashboard(tmp_path, monkeypatch)
    viewer = window._show_viewer()
    receiver = ZmqReceiver({"Pil300K": "tcp://127.0.0.1:1", "Eig1M": "tcp://127.0.0.1:2"})
    viewer._connect_plan_handoff(receiver)
    for detector in files:
        receiver.run_started.emit(detector, "512", "uid-39")
    for detector, paths in files.items():
        for path in paths:
            receiver.image_received.emit(detector, path, {})
    for detector in files:
        receiver.run_stopped.emit(detector, "512", {"exit_status": "success", "run_uid": "uid-39"})
    assert _wait_for(lambda: len(window.tasks) == 1)
    assert len(window.tasks[0].eig1m_files) == 12
