from __future__ import annotations

from pathlib import Path

from aswaxs_live.workflows import queue
from aswaxs_live.workflows.queue import task_from_json, task_to_json
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec


def _task(tmp_path: Path, names: list[str]) -> TaskSpec:
    return TaskSpec(
        task_name="demo",
        raw_folder=str(tmp_path / "raw"),
        output_dir=str(tmp_path / "out"),
        num_energies=1,
        num_groups=3,
        num_frames=1,
        pil300k_poni="",
        pil300k_mask="",
        eig1m_poni="",
        eig1m_mask="",
        reduction_mode="saxs",
        asaxs_pairs=[AsaxsPair("AuNP_series", 0, 0)],
        saxs_group_names=names,
    )


def _dat(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("q I sigma\n", encoding="utf-8")
    return path


def test_group_name_map_skips_unnamed_and_extra_groups(tmp_path):
    task = _task(tmp_path, ["", " water ", "film", "beyond the group count"])

    assert task.saxs_group_name_map() == {2: "water", 3: "film"}


def test_group_names_survive_the_queue_file_and_old_queues_load(tmp_path):
    task = _task(tmp_path, ["GC", "", "film"])

    assert task_from_json(task_to_json(task)).saxs_group_names == ["GC", "", "film"]
    old = task_to_json(task)
    del old["saxs_group_names"]
    assert task_from_json(old).saxs_group_names == []


def test_renamed_groups_are_exported_again_and_old_files_removed(tmp_path):
    task = _task(tmp_path, ["", "water", ""])
    folder = tmp_path / "out" / "ASWAXS format" / "AuNP_series"
    _dat(folder, "AuNP_series_001_final.dat")
    _dat(folder, "AuNP_series_002_water_final.dat")
    _dat(folder, "AuNP_series_003_final.dat")
    assert not queue._saxs_dat_names_changed(task)

    task.saxs_group_names = ["", "water", "film"]  # group 3 named after the run
    assert queue._saxs_dat_names_changed(task)
    task.saxs_group_names = ["", "", ""]  # group 2 unnamed again
    assert queue._saxs_dat_names_changed(task)

    task.saxs_group_names = ["", "buffer", ""]
    written = [
        _dat(folder, "AuNP_series_001_final.dat"),
        _dat(folder, "AuNP_series_002_buffer_final.dat"),
        _dat(folder, "AuNP_series_003_final.dat"),
    ]
    other = _dat(folder, "notes_final.dat")  # not one of this output's group files

    assert queue._remove_stale_saxs_dat(task, written) == 1
    assert sorted(path.name for path in folder.glob("*.dat")) == [
        "AuNP_series_001_final.dat",
        "AuNP_series_002_buffer_final.dat",
        "AuNP_series_003_final.dat",
        other.name,
    ]
    assert not queue._saxs_dat_names_changed(task)
