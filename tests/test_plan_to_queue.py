"""Finished online plan -> reduction task (6.26.0): the Qt-free part.

Plan info (the online reducer's file list and stop status) + the EasyBluesky plans_log.jsonl
entry + a positions CSV that matches the logged coordinates -> TaskSpec + attention lines.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aswaxs_live.workflows.plan_task import (
    FinishedPlan,
    PlanCollector,
    build_plan_task,
    find_plan_log_entry,
    plan_scan,
    queued_scan_keys,
    read_plans_log,
)
from aswaxs_live.workflows.positions_csv import match_positions, read_positions_csv
from aswaxs_live.workflows.task import TaskSpec, task_output_dir

HEADER = "name,s_x,s_y,s_z,role,layout,group,solvent_group,note\n"
SAMPLE = "FC_Test"


def _raw_tree(tmp_path: Path, *, scan: int = 39, count: int = 12, detectors=("Pil300K", "Eig1M"), sample: str = SAMPLE) -> Path:
    root = tmp_path / "Exp" / sample
    for detector in detectors:
        folder = root / detector
        folder.mkdir(parents=True, exist_ok=True)
        for number in range(1, count + 1):
            (folder / f"{sample}_S_{scan:04d}_{number:04d}.h5").write_bytes(b"")
    return root


def _plan(root: Path, *, scan: int = 39, detectors=("Pil300K", "Eig1M"), status: str = "success", sample: str = SAMPLE) -> FinishedPlan:
    files = {
        detector: [str(path) for path in sorted((root / detector).glob(f"{sample}_S_{scan:04d}_*.h5"))]
        for detector in detectors
    }
    setup = {
        "Pil300K": {"poni": "C:/cal/saxs.poni", "mask": "C:/cal/saxs.msk", "monitor": "SPDS"},
        "Eig1M": {"poni": "C:/cal/waxs.poni", "mask": "C:/cal/waxs.msk", "monitor": "SPDS"},
    }
    return FinishedPlan(files=files, scan_id="512", run_uid="run-1", exit_status=status, setup=setup)


def _entry(*, scan: int = 39, sample: str = SAMPLE, xs=(1.0, 2.0, 3.0), ys=(5.0, 5.0, 5.0), frames: int = 2,
           status: str = "success", run_uid: str = "run-1") -> dict:
    args: list = ["xtal_ene"]
    if xs:
        args += ["SyrInfuseRate", [0.01] * len(xs), "s_x", list(xs), "s_y", list(ys)]
    return {
        "timestamp": "2026-12-19T10:30:15", "uid": "plan-uid", "run_uids": [run_uid], "name": "aswaxs_energy_scan_new",
        "args": args, "kwargs": {"num_frame": frames, "md": {"sample_name": sample, "scan_num": scan}},
        "exit_status": status, "duration_s": 12.0, "scan_num": scan,
    }


def _csv(path: Path, rows: list[str]) -> Path:
    path.write_text(HEADER + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


FULL_ROWS = [
    "GC,1.0,5.0,23.46,GC,freeform,,,",
    "Water,2.0,5.0,23.46,Solvent,freeform,,,",
    "s1,3.0,5.0,23.46,Sample,freeform,,Water,",
]


# ---------------------------------------------------------------- positions CSV


def test_csv_comment_and_skip_lines_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "pos.csv"
    path.write_text(
        "# made with sample stage\n" + HEADER
        + "GC,1.0,5.0,23.46,GC,freeform,,,\n"
        + "# Skip: name=PTFE | s_x=9.0 | s_y=9.0 | role=Skip,,,,,,,,\n"
        + "s1,3.0,5.0,23.46,,freeform,,,\n",
        encoding="utf-8-sig",
    )
    table = read_positions_csv(path)
    assert [row.name for row in table.rows] == ["GC", "s1"]
    assert [row.row for row in table.rows] == [1, 2]
    assert table.rows[1].role == "Sample"  # blank role = the sample-stage app's default
    assert {"s_x", "s_y", "s_z"} <= set(table.columns)


def test_csv_match_needs_every_logged_position_on_exactly_one_row(tmp_path: Path) -> None:
    table = read_positions_csv(_csv(tmp_path / "a.csv", FULL_ROWS + ["Extra,40.0,5.0,23.46,Sample,freeform,,,"]))
    rows, problem = match_positions(table, {"s_x": [1.0, 2.0, 3.0005], "s_y": [5.0, 5.0, 5.0], "SyrInfuseRate": [1, 2, 3]})
    assert problem == "" and [row.name for row in rows] == ["GC", "Water", "s1"]
    rows, problem = match_positions(table, {"s_x": [1.0, 2.0, 3.002], "s_y": [5.0, 5.0, 5.0]})
    assert rows is None and "3" in problem  # position 3 is off by 2 um
    twice = read_positions_csv(_csv(tmp_path / "b.csv", FULL_ROWS + ["Again,1.0,5.0,23.46,Sample,freeform,,,"]))
    rows, problem = match_positions(twice, {"s_x": [1.0, 2.0, 3.0], "s_y": [5.0, 5.0, 5.0]})
    assert rows is None and "2 rows" in problem
    rows, problem = match_positions(table, {"SyrInfuseRate": [1, 2, 3]})
    assert rows is None  # no logged motor is a CSV column


# ---------------------------------------------------------------- plans_log.jsonl


def test_plans_log_lines_are_read_and_bad_lines_skipped(tmp_path: Path) -> None:
    path = tmp_path / "plans_log.jsonl"
    path.write_text(json.dumps(_entry(scan=38)) + "\n{not json\n" + json.dumps(_entry()) + "\n", encoding="utf-8")
    assert [entry["scan_num"] for entry in read_plans_log(path)] == [38, 39]
    assert read_plans_log(tmp_path / "missing.jsonl") == []


def test_log_entry_matched_by_scan_and_sample_and_raw_names_win(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    scan = plan_scan(_plan(root))
    entry, notes = find_plan_log_entry([_entry(scan=38), _entry(run_uid="other")], scan, run_uid="")
    assert entry is not None and entry["scan_num"] == 39 and notes == []
    entry, notes = find_plan_log_entry([_entry(sample="Renamed", run_uid="x")], scan, run_uid="")
    assert entry is not None
    assert any("Renamed" in note and SAMPLE in note for note in notes)
    assert find_plan_log_entry([_entry(scan=40, run_uid="x")], scan, run_uid="") == (None, [])
    # With the run uid known, an earlier run's line with the same scan number waits for the fallback.
    earlier = [_entry(run_uid="earlier-run")]
    assert find_plan_log_entry(earlier, scan, run_uid="run-1", scan_fallback=False) == (None, [])
    assert find_plan_log_entry(earlier, scan, run_uid="run-1")[0] is not None
    assert find_plan_log_entry(earlier + [_entry(sample="Other", run_uid="run-1")], scan, "run-1")[0]["run_uids"] == ["run-1"]


# ---------------------------------------------------------------- scan identity


def test_plan_scan_comes_from_the_raw_file_names(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    scan = plan_scan(_plan(root))
    assert scan.sample_root == root and scan.sample_name == SAMPLE and scan.scan_number == 39
    assert scan.task_name == f"{SAMPLE}_S0039"
    assert scan.experiment_dir == root.parent
    assert plan_scan(FinishedPlan(files={"Pil300K": [], "Eig1M": []})) is None  # alignment: nothing saved


# ---------------------------------------------------------------- the task


def test_complete_plan_fills_everything_and_still_needs_attention(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)  # 2 energies x 3 groups x 2 frames = 12 files per detector
    _csv(root.parent / "ASWAXS_Positions.csv", FULL_ROWS)
    plan = _plan(root)
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert isinstance(task, TaskSpec)
    assert task.task_name == f"{SAMPLE}_S0039"
    assert Path(task.raw_folder) == root
    assert Path(task.output_dir) == task_output_dir(root, task.task_name)
    assert (task.num_energies, task.num_groups, task.num_frames) == (2, 3, 2)
    assert task.reduction_mode == "asaxs" and task.detector_mode == "both"
    assert len(task.pil300k_files) == len(task.eig1m_files) == 12
    assert Path(task.pil300k_files[0]).name == f"{SAMPLE}_S_0039_0001.h5"
    assert (task.pil300k_count, task.eig1m_count) == (12, 12)
    assert (task.pil300k_poni, task.eig1m_mask) == ("C:/cal/saxs.poni", "C:/cal/waxs.msk")
    assert (task.pil300k_monitor_key, task.eig1m_monitor_key) == ("SPDS", "SPDS")
    assert (task.gc_group, task.air_group, task.empty_group) == (1, None, None)
    assert [(p.output_name, p.sample_group, p.solvent_group) for p in task.asaxs_pairs] == [("s1", 3, 2)]
    assert task.status == "Needs Attention"
    assert any("ASWAXS_Positions.csv" in line for line in lines)
    assert any("no Air" in line for line in lines) and any("no Empty" in line for line in lines)
    assert all(";" not in line for line in lines)


def test_one_energy_is_saxs_with_group_names(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path, count=6)  # 1 energy x 3 groups x 2 frames
    _csv(root.parent / "pos.csv", FULL_ROWS)
    plan = _plan(root)
    task, _lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert task.reduction_mode == "saxs" and task.num_energies == 1
    assert task.saxs_group_names == ["GC", "Water", "s1"]
    assert task.xanos_output_name() == SAMPLE


def test_counts_that_do_not_divide_fill_no_files(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path, count=13)
    plan = _plan(root)
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert task.pil300k_files == [] and task.eig1m_files == []
    assert (task.pil300k_count, task.eig1m_count) == (13, 13)
    assert any("13" in line and "3 groups" in line and "2 frames" in line for line in lines)


def test_failed_plan_says_so_first_with_file_counts(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path, count=7, detectors=("Pil300K",))
    plan = _plan(root, detectors=("Pil300K",), status="abort")
    task, lines = build_plan_task(plan, plan_scan(plan), _entry(status="abort"))
    assert lines[0].startswith("plan aborted") and "7 Pil300K" in lines[0]
    assert task.detector_mode == "pil300k"
    _failed_task, failed_lines = build_plan_task(plan, plan_scan(plan), _entry(status="fail"))
    assert failed_lines[0].startswith("plan failed")


def test_no_log_entry_still_makes_a_task(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    plan = _plan(root)
    task, lines = build_plan_task(plan, plan_scan(plan), None)
    assert task.task_name == f"{SAMPLE}_S0039"
    assert any("plan log entry not found" in line for line in lines)
    assert task.pil300k_files == []  # groups and frames unknown: no energy split
    assert task.asaxs_pairs == [] and task.gc_group is None


def test_single_spot_plan_is_one_group(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path, count=4)
    plan = _plan(root)
    task, _lines = build_plan_task(plan, plan_scan(plan), _entry(xs=(), ys=(), frames=2))
    assert (task.num_energies, task.num_groups, task.num_frames) == (2, 1, 2)


def test_csvs_that_disagree_fill_no_roles(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    _csv(root.parent / "a.csv", FULL_ROWS)
    _csv(root.parent / "b.csv", [FULL_ROWS[0], FULL_ROWS[1], "s1,3.0,5.0,23.46,Empty,freeform,,,"])
    plan = _plan(root)
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert task.asaxs_pairs == [] and task.gc_group is None and task.empty_group is None
    assert any("a.csv" in line and "b.csv" in line for line in lines)


def test_agreeing_csvs_use_one_and_the_sample_folder_comes_first(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    _csv(root.parent / "a.csv", FULL_ROWS)
    _csv(root.parent / "b.csv", FULL_ROWS + ["Other,50.0,5.0,23.46,Sample,freeform,,,"])
    plan = _plan(root)
    _task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert any("a.csv" in line and "b.csv" in line and "same" in line for line in lines)
    _csv(root / "here.csv", [FULL_ROWS[0], FULL_ROWS[1], "Mine,3.0,5.0,23.46,Sample,freeform,,Water,"])
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert [p.output_name for p in task.asaxs_pairs] == ["Mine"]
    assert any("here.csv" in line for line in lines)


def test_no_matching_csv_fills_no_names(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    _csv(root.parent / "far.csv", ["GC,10.0,5.0,23.46,GC,freeform,,,"])
    plan = _plan(root)
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert task.asaxs_pairs == [] and task.gc_group is None
    assert any("far.csv" in line and "no positions CSV" in line for line in lines)


def test_reducer_list_is_used_when_the_disk_is_not_reachable(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    plan = _plan(root)
    for detector in ("Pil300K", "Eig1M"):
        for path in (root / detector).iterdir():
            path.unlink()
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert len(task.pil300k_files) == 12


# ---------------------------------------------------------------- de-duplication


def test_queued_scan_keys_come_from_file_names(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    plan = _plan(root)
    scan = plan_scan(plan)
    task, _ = build_plan_task(plan, scan, _entry())
    assert scan.key in queued_scan_keys([task])
    by_hand = TaskSpec("mine", str(root), str(tmp_path / "out"), 2, 3, 2, "", "", "", "", pil300k_files=list(task.pil300k_files))
    assert scan.key in queued_scan_keys([by_hand])
    assert scan.key not in queued_scan_keys([TaskSpec("other", str(root), "", 1, 1, 1, "", "", "", "")])


# ---------------------------------------------------------------- collecting a plan's files


def test_collector_joins_both_detectors_of_one_run() -> None:
    collector = PlanCollector()
    collector.start("Pil300K", "12", "uid-1")
    collector.start("Eig1M", "12", "uid-1")
    collector.add_file("Pil300K", "a_S_0039_0001.h5")
    collector.add_file("Eig1M", "b_S_0039_0001.h5")
    collector.add_file("Pil300K", "a_S_0039_0001.h5")  # repeated message: once
    key = collector.stop("Pil300K", "12", {"exit_status": "success", "run_uid": "uid-1"})
    assert not collector.complete(key, ("Pil300K", "Eig1M"))
    assert collector.stop("Eig1M", "12", {"exit_status": "success", "run_uid": "uid-1"}) == key
    assert collector.complete(key, ("Pil300K", "Eig1M"))
    plan = collector.pop(key)
    assert plan.files == {"Pil300K": ["a_S_0039_0001.h5"], "Eig1M": ["b_S_0039_0001.h5"]}
    assert (plan.scan_id, plan.run_uid, plan.exit_status) == ("12", "uid-1", "success")
    assert collector.pop(key) is None


def test_collector_files_before_a_start_document_still_count() -> None:
    collector = PlanCollector()
    collector.add_file("Eig1M", "x_S_0001_0001.h5")
    key = collector.stop("Eig1M", "", {"exit_status": "success"})
    assert collector.complete(key, ("Eig1M",))
    assert collector.pop(key).files == {"Eig1M": ["x_S_0001_0001.h5"]}


def test_unpaired_samples_keep_their_names_in_the_attention_list(tmp_path: Path) -> None:
    root = _raw_tree(tmp_path)
    _csv(root.parent / "pos.csv", [FULL_ROWS[0], "Empty,2.0,5.0,23.46,Sample,freeform,,,", "Water,3.0,5.0,23.46,Sample,freeform,,,"])
    plan = _plan(root)
    task, lines = build_plan_task(plan, plan_scan(plan), _entry())
    assert task.asaxs_pairs == []
    assert "unpaired samples: group 2 Empty, group 3 Water" in lines
    assert any(line.endswith("pos.csv") for line in lines)  # one CSV: no "give the same"
