"""The online browser keeps every plan: live curves in RAM, earlier plans read back from frames_1d files."""

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from aswaxs_live.app.qt import QtWidgets
from aswaxs_live.reduction.frame_curves import FRAME_CURVES_GROUP
from aswaxs_live.tools.online_reducer.config import OnlineConfig
from aswaxs_live.tools.online_reducer.engine import OnlineReductionEngine
from aswaxs_live.tools.online_reducer.session import HistoryIndex, find_plan_files, read_plan_file
from aswaxs_live.tools.online_reducer.workspace import OnlineAnalysisWorkspace


SHAPE = (32, 32)
_APP = None


def _app() -> QtWidgets.QApplication:
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def _config(tmp_path: Path) -> OnlineConfig:
    poni = tmp_path / "cal" / "test.poni"
    mask = tmp_path / "cal" / "mask.npy"
    poni.parent.mkdir()
    AzimuthalIntegrator(dist=0.2, poni1=0.0016, poni2=0.0016, pixel1=0.0001, pixel2=0.0001).save(str(poni))
    np.save(mask, np.zeros(SHAPE, dtype=np.uint8))
    return OnlineConfig(
        pil300k_poni=str(poni), pil300k_mask=str(mask), eig1m_poni=str(poni), eig1m_mask=str(mask),
        npt=50, file_ready_timeout_seconds=0.2,
    )


def _raw(tmp_path: Path, scan: int, number: int, detector: str) -> Path:
    path = tmp_path / "Beamtime" / "Sample_A" / detector / f"Sample_A_S_{scan:04d}_{number:04d}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        rng = np.random.default_rng(scan * 100 + number + (7 if detector == "Eig1M" else 0))
        handle.create_dataset("entry/data/data", data=rng.poisson(50, SHAPE).astype(np.float32))
        nd = handle.create_group("entry/instrument/NDAttributes")
        nd.create_dataset("Mono_Energy", data=12.0)
        nd.create_dataset("SPDS", data=100.0 + number)
        nd.create_dataset("WPDS", data=200.0 + number)
    return path


def _run_plan(engine: OnlineReductionEngine, tmp_path: Path, scan: int, files: int) -> None:
    for detector in ("Pil300K", "Eig1M"):
        engine.reset_detector(detector, str(scan))
    for number in range(1, files + 1):
        for detector in ("Pil300K", "Eig1M"):
            engine.process_file(detector, str(_raw(tmp_path, scan, number, detector)), None)
    for detector in ("Pil300K", "Eig1M"):
        engine.finalize_plan(detector, str(scan))


def _live_session(tmp_path: Path, history: Path):
    config = _config(tmp_path)
    engine = OnlineReductionEngine(config)
    errors: list[str] = []
    engine.error.connect(errors.append)
    engine.initialize()
    workspace = OnlineAnalysisWorkspace(history_path=history)
    engine.curve_ready.connect(workspace.add_curve)
    engine.detector_reset.connect(workspace.clear_detector)
    return engine, workspace, errors


def _plan_labels(workspace: OnlineAnalysisWorkspace) -> list[str]:
    tree = workspace.curve_tree
    return [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]


def test_new_plan_keeps_the_old_one_and_reads_its_curves_back_from_disk(tmp_path: Path) -> None:
    _app()
    engine, workspace, errors = _live_session(tmp_path, tmp_path / "history.json")
    _run_plan(engine, tmp_path, 140, 3)
    first_plan = [r for r in workspace.store.records if r.scan_id == "140"]
    live_copy = {(r.detector, r.source_path): r.intensity.copy() for r in first_plan}
    assert all(r.on_disk for r in first_plan)

    _run_plan(engine, tmp_path, 141, 2)
    assert not errors
    assert _plan_labels(workspace) == ["Sample_A · S140", "Sample_A · S141"]
    assert len(workspace.file_rows()) == 5
    # The finished plan's arrays were dropped; the live plan's are in RAM.
    assert not any(r.loaded for r in first_plan)
    assert all(r.loaded for r in workspace.store.records if r.scan_id == "141")

    workspace.curve_tree.clearSelection()
    workspace.curve_tree.topLevelItem(0).setSelected(True)  # the whole earlier plan
    workspace.plot_selected(user=True)
    assert len(workspace.curve_axis.get_lines()) == 6
    for record in first_plan:  # read back = what was shown live (I / monitor)
        np.testing.assert_allclose(record.intensity, live_copy[(record.detector, record.source_path)], rtol=1e-6)

    workspace.qc_buttons["Eig1M"].click()
    assert workspace.selection_status.text().startswith("QC calculated from 3 ")


def test_history_list_survives_a_restart(tmp_path: Path) -> None:
    _app()
    history = tmp_path / "appdata" / "online_reducer_history.json"
    engine, workspace, _errors = _live_session(tmp_path, history)
    _run_plan(engine, tmp_path, 140, 2)
    _run_plan(engine, tmp_path, 141, 2)
    saved = json.loads(history.read_text(encoding="utf-8"))["frames_1d_files"]
    assert len(saved) == 4 and all(path.endswith("_frames_1d.h5") for path in saved)

    reopened = OnlineAnalysisWorkspace(history_path=history)
    reopened.load_history()  # what the window does when it opens (in the background)
    assert reopened.wait_for_history()
    assert _plan_labels(reopened) == ["Sample_A · S140", "Sample_A · S141"]
    top = reopened.curve_tree.topLevelItem(1)
    assert (top.text(1), top.text(2), top.childCount()) == ("2", "2", 2)
    assert not any(record.loaded for record in reopened.store.records)  # names only until plotted

    reopened.select_rows([0, 1])
    reopened.plot_selected(user=True)
    assert len(reopened.curve_axis.get_lines()) == 4
    assert "S_0140_0001" in reopened.curve_axis.get_lines()[0].get_label()

    # A live plan after the restart goes under its own node, after the saved ones.
    q = np.geomspace(0.01, 0.3, 50)
    reopened.add_curve({
        "detector": "Pil300K", "experiment_title": "Sample_A", "scan_id": "142", "sequence_index": 1,
        "energy_index": 1, "group_index": 1, "frame_index": 1, "source_path": "x/Sample_A/Pil300K/Sample_A_S_0142_0001.h5",
        "q": q, "intensity": 1 / q, "sigma": 0.01 / q,
    })
    assert _plan_labels(reopened)[-1] == "Sample_A · S142"


def test_folder_search_lists_each_plan_once_and_remove_keeps_files(tmp_path: Path) -> None:
    _app()
    engine, _workspace, _errors = _live_session(tmp_path, tmp_path / "first.json")
    _run_plan(engine, tmp_path, 140, 2)
    files = find_plan_files(tmp_path / "Beamtime")
    assert len(files) == 2
    plan = read_plan_file(files[0])
    assert (plan.experiment, plan.scan_id, len(plan.source_paths)) == ("Sample_A", "140", 2)

    history = tmp_path / "second.json"
    workspace = OnlineAnalysisWorkspace(history_path=history)
    workspace.load_history(folder=str(tmp_path / "Beamtime"), background=False)
    workspace.load_history(folder=str(tmp_path / "Beamtime"), background=False)  # again: no duplicates
    assert _plan_labels(workspace) == ["Sample_A · S140"]  # SAXS and WAXS files share the node
    assert len(workspace.file_rows()) == 2 and len(workspace.store.records) == 4
    assert sorted(HistoryIndex(history).paths) == sorted(files)

    workspace.curve_tree.topLevelItem(0).setSelected(True)
    workspace.remove_selected_plans()
    assert workspace.curve_tree.topLevelItemCount() == 0 and workspace.store.records == []
    assert HistoryIndex(history).paths == []
    assert all(Path(path).is_file() for path in files)  # only the list changed


def test_missing_saved_file_stays_in_history_and_is_reported(tmp_path: Path) -> None:
    _app()
    history = tmp_path / "history.json"
    gone = str(tmp_path / "offline_drive" / "X_S7_Pil300K_frames_1d.h5")
    HistoryIndex(history).add([gone])
    workspace = OnlineAnalysisWorkspace(history_path=history)
    workspace.load_history(background=False)
    assert workspace.curve_tree.topLevelItemCount() == 0
    assert "not found" in workspace.selection_status.text()
    assert HistoryIndex(history).paths == [gone]  # a drive that is not mounted now may be later


def test_engine_payload_points_at_its_saved_row(tmp_path: Path) -> None:
    _app()
    config = _config(tmp_path)
    engine = OnlineReductionEngine(config)
    engine.initialize()
    curves = []
    engine.curve_ready.connect(curves.append)
    engine.reset_detector("Pil300K", "9")
    for number in (1, 2):
        engine.process_file("Pil300K", str(_raw(tmp_path, 9, number, "Pil300K")), None)
    assert [curve["frames_1d_row"] for curve in curves] == [0, 1]
    assert curves[0]["scan_id"] == "9" and curves[0]["run_id"]
    with h5py.File(curves[1]["frames_1d_path"], "r") as handle:
        group = handle[FRAME_CURVES_GROUP]
        row = group["I"][1] / group["monitor_value"][1]
        assert group["source_name"].asstr()[1] == "Sample_A_S_0009_0002.h5"
    np.testing.assert_allclose(curves[1]["intensity"], row, rtol=1e-6)
