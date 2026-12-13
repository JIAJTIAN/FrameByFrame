"""SAXS only has no GC / air / empty group: groups are named by their samples (6.10.0)."""

from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.tools.iq_viewer.viewer import group_roles
from aswaxs_live.workflows.frame_review import group_titles
from aswaxs_live.workflows.queue import AsaxsPair, TaskSpec, record_task_run_timing


def _saxs_task(tmp_path: Path) -> TaskSpec:
    return TaskSpec(
        task_name="saxs_names",
        raw_folder="raw",
        output_dir=str(tmp_path),
        num_energies=1,
        num_groups=4,
        num_frames=1,
        pil300k_poni="pil.poni",
        pil300k_mask="pil.msk",
        eig1m_poni="eig.poni",
        eig1m_mask="eig.msk",
        reduction_mode="saxs",
        # The hidden Samples-page fields keep their defaults in SAXS mode.
        gc_group=1,
        air_group=2,
        empty_group=3,
        asaxs_pairs=[AsaxsPair("run_A", 0, 0)],
        saxs_group_names=["Au_10nm", "", "SiO2", "water"],
    )


def test_saxs_task_has_no_calibration_roles(tmp_path: Path) -> None:
    task = _saxs_task(tmp_path)
    assert task.role_groups() == {}
    assert task.saxs_group_name_list() == ["Au_10nm", "", "SiO2", "water"]
    asaxs = TaskSpec(**{**task.__dict__, "reduction_mode": "asaxs"})
    assert asaxs.role_groups() == {"GC": 1, "air": 2, "empty": 3}


def test_saxs_record_and_viewer_use_sample_names(tmp_path: Path) -> None:
    task = _saxs_task(tmp_path)
    with h5py.File(task.combined_h5_path(), "w") as handle:
        handle.create_group("entry")
    record_task_run_timing(task, 1.0, "2026-12-13T00:00:00+00:00")

    with h5py.File(task.combined_h5_path(), "r") as handle:
        roles = handle["/entry/task/sample_roles"]
        assert roles["gc_group"][()].decode() == "unknown"
        assert roles["saxs_output_name"][()].decode() == "run_A"
        assert group_roles(handle) == {1: "Au_10nm", 3: "SiO2", 4: "water"}


def test_viewer_ignores_hidden_defaults_in_older_saxs_files(tmp_path: Path) -> None:
    path = tmp_path / "old_saxs.h5"
    with h5py.File(path, "w") as handle:
        task = handle.create_group("entry/task")
        task["reduction_mode"] = "saxs"
        roles = task.create_group("sample_roles")
        roles["gc_group"], roles["air_group"], roles["empty_group"] = 1, 2, 3
        pair = roles.create_group("asaxs_pairs/item_0000")
        pair["output_name"], pair["sample_group"], pair["solvent_group"] = "run_A", 0, 0
    with h5py.File(path, "r") as handle:
        assert group_roles(handle) == {}

    asaxs = tmp_path / "asaxs.h5"
    with h5py.File(asaxs, "w") as handle:
        task = handle.create_group("entry/task")
        task["reduction_mode"] = "asaxs"
        roles = task.create_group("sample_roles")
        roles["gc_group"], roles["air_group"], roles["empty_group"] = 1, 2, 3
    with h5py.File(asaxs, "r") as handle:
        assert group_roles(handle) == {1: "GC", 2: "air", 3: "empty"}


def test_frame_review_titles_for_saxs(tmp_path: Path) -> None:
    titles = group_titles(_saxs_task(tmp_path), 4)
    assert titles == {1: "Group 1 · Au_10nm", 2: "Group 2", 3: "Group 3 · SiO2", 4: "Group 4 · water"}
