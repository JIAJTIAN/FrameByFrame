"""Per-sample (per-pair) energy offset, applied to the sample and its solvent/Air/GC/Empty (6.2.9)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from aswaxs_live.reduction import aswaxs_sequence as seq
from aswaxs_live.workflows import queue
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec

E0 = 10.0  # Mono_Energy metadata, keV
Q0 = np.linspace(0.01, 0.5, 60)  # q at E0 for this detector geometry
GROUPS = {1: "gc", 2: "air", 3: "empty", 4: "sampleA", 5: "water", 6: "sampleB"}


def _shape(group: int, q: np.ndarray) -> np.ndarray:
    # Each group's intensity is a smooth function of scattering angle, i.e. of q0 = q * E0 / E.
    return 1.0 + group * np.exp(-((q * 3.0) ** 2)) + 0.1 * group * q


def _averages(applied_offset_ev: float, energies: int = 2) -> list[seq.GroupAverage]:
    """Group averages as the integration step stores them with the task offset already applied."""
    rows = []
    for e in range(energies):
        metadata_e = E0 + 0.2 * e
        energy = metadata_e + applied_offset_ev / 1000.0
        q = Q0 * energy / metadata_e
        for group in GROUPS:
            intensity = _shape(group, Q0)  # same detector pixels, so the same intensity per bin
            rows.append(
                seq.GroupAverage(e, group, q, energy, intensity, 0.01 * intensity, 1, 1, 0, [0], [], 1.0, 1.0)
            )
    return rows


def _args(task_offset_ev: float, pairs: list[str]) -> argparse.Namespace:
    return argparse.Namespace(
        sample_group=None, air_group=2, empty_group=3, water_group=None, gc_group=1,
        gc_reference_file=None, gc_q_range=[0.03, 0.2], capillary_thickness=0.15, gc_thickness=0.1055,
        subtract_fluorescence=False, fluorescence_level=None, fluorescence_reference="latest",
        fluorescence_q_range=[0.4, 0.5], asaxs_pair=pairs, asaxs_extraction_plan=None,
        asaxs_output_name="sample", write_text_output=False, energy_offset_ev=task_offset_ev,
    )


def _outputs(averages, args, tmp_path):
    out = []
    for recipe in seq.extraction_recipes(args):
        out.extend(seq.final_outputs_for_recipe(averages, args, tmp_path, recipe, write_text=False))
    return {(o.output_name, o.energy_index): o for o in out}


def test_pair_offset_matches_integrating_at_that_offset(tmp_path: Path) -> None:
    # Task offset 5 eV applied at integration; sample A has its own total offset of 20 eV.
    shifted = _outputs(_averages(5.0), _args(5.0, ["A:4:5:20", "B:6:5"]), tmp_path)
    # Reference: everything integrated at 20 eV (A) or at the task's 5 eV (B).
    at20 = _outputs(_averages(20.0), _args(20.0, ["A:4:5"]), tmp_path)
    at5 = _outputs(_averages(5.0), _args(5.0, ["B:6:5"]), tmp_path)
    for e in (0, 1):
        a, ref = shifted[("A", e)], at20[("A", e)]
        assert a.energy_kev == pytest.approx(E0 + 0.2 * e + 0.020)
        np.testing.assert_allclose(a.q, ref.q, rtol=1e-12)
        np.testing.assert_allclose(a.I, ref.I, rtol=1e-12)
        for col, ref_col in zip(a.component_columns, ref.component_columns):  # Air, Empty, GC, water too
            np.testing.assert_allclose(col, ref_col, rtol=1e-12)
        assert a.metadata["gc_calibration_factor"] == ref.metadata["gc_calibration_factor"]
        assert a.metadata["energy_offset_ev"] == pytest.approx(20.0)
        assert a.metadata["energy_offset_source"] == "sample"

        b, ref_b = shifted[("B", e)], at5[("B", e)]  # no own offset: the task offset, unchanged
        assert b.energy_kev == pytest.approx(E0 + 0.2 * e + 0.005)
        np.testing.assert_allclose(b.I, ref_b.I, rtol=1e-12)
        np.testing.assert_allclose(b.q, ref_b.q, rtol=1e-12)
        assert b.metadata["energy_offset_source"] == "task"


def test_shared_groups_are_not_modified_in_place(tmp_path: Path) -> None:
    averages = _averages(0.0)
    before = [avg.q.copy() for avg in averages]
    _outputs(averages, _args(0.0, ["A:4:5:-30", "B:6:5:12"]), tmp_path)
    for avg, q in zip(averages, before):
        np.testing.assert_array_equal(avg.q, q)
        assert avg.energy_kev in (E0, E0 + 0.2)


def test_shift_needs_a_recorded_energy() -> None:
    avg = _averages(0.0, energies=1)[0]
    avg.energy_kev = None
    with pytest.raises(ValueError, match="no recorded energy"):
        seq.shift_group_averages([avg], 3.0)
    assert seq.shift_group_averages([avg], 0.0) == [avg]  # no shift requested: nothing needed


def test_pair_text_formats() -> None:
    assert AsaxsPair("A", 4, 5).cli_value() == "A:4:5"  # old files: corrections record unchanged
    text = AsaxsPair("A", 4, 5, -2.5).cli_value()
    recipe = seq._parse_extraction_pair(text)
    assert (recipe.sample_group, recipe.water_group, recipe.energy_offset_ev) == (4, 5, -2.5)
    assert seq._parse_extraction_pair("A:4:5:").energy_offset_ev is None
    with pytest.raises(ValueError):
        seq._parse_extraction_pair("A:4:5:1:2")
    plan = seq._recipe_from_mapping({"output_name": "A", "sample_group": "4", "solvent_group": "5", "energy_offset_ev": "7"})
    assert plan.energy_offset_ev == 7.0


def _task(**kw) -> TaskSpec:
    base = dict(task_name="t", raw_folder="", output_dir="out", num_energies=2, num_groups=6, num_frames=1,
                pil300k_poni="a.poni", pil300k_mask="a.npy", eig1m_poni="", eig1m_mask="",
                gc_group=1, air_group=2, empty_group=3)
    base.update(kw)
    return TaskSpec(**base)


def test_queue_carries_pair_offsets_to_corrections_and_stitching() -> None:
    task = _task(energy_offset_ev=5.0, asaxs_pairs=[AsaxsPair("A", 4, 5, 20.0), AsaxsPair("B", 6, 5)])
    again = queue.task_from_json(queue.task_to_json(task))
    assert [p.energy_offset_ev for p in again.asaxs_pairs] == [20.0, None]
    settings = queue._stitched_asaxs_settings(task)
    assert settings.energy_offset_ev == 5.0 and settings.asaxs_pairs == ("A:4:5:20.0", "B:6:5")
    record = queue.task_corrections_record(task, "reduction", None)
    changed = queue.task_corrections_record(
        _task(energy_offset_ev=5.0, asaxs_pairs=[AsaxsPair("A", 4, 5, 21.0), AsaxsPair("B", 6, 5)]), "reduction", None
    )
    assert record != changed  # a changed pair offset is reported on a finished task
    # Queues saved before 6.2.9 have no offset key.
    legacy = queue.task_to_json(_task(asaxs_pairs=[AsaxsPair("A", 4, 5)]))
    assert queue.task_from_json(legacy).asaxs_pairs[0].energy_offset_ev is None


def test_task_builder_pair_offset_column(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    window.raw_folder_edit.setText(str(tmp_path / "s"))
    window._set_reduction_mode("asaxs")
    window.clear_pair_rows()
    window._append_pair_row("A", "4", "5", "-2.5")
    window._append_pair_row("B", "6", "5", "")
    task = window.builder_task()
    assert [p.energy_offset_ev for p in task.asaxs_pairs] == [-2.5, None]
    assert window.builder_settings_payload()["pairs"][0]["energy_offset_ev"] == "-2.5"

    window.clear_pair_rows()
    window.populate_builder_from_task(task)
    assert window._table_text(window.pair_table, 0, dashboard.PAIR_OFFSET_COLUMN) == "-2.5"
    assert window._table_text(window.pair_table, 1, dashboard.PAIR_OFFSET_COLUMN) == ""

    window._append_pair_row("C", "2", "5", "abc")
    with pytest.raises(ValueError, match="not a number"):
        window.builder_task()
    window.close()
