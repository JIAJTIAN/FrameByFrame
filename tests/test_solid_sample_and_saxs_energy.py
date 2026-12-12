"""Solid ASAXS samples (background as solvent) and SAXS-only energy count (6.2.3)."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from aswaxs_live.reduction import aswaxs_sequence as seq
from aswaxs_live.workflows.queue import _group_role_problems
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec


def _task(pairs, gc=1, air=2, empty=3, groups=6) -> TaskSpec:
    return TaskSpec(task_name="solid", raw_folder="", output_dir="", num_energies=2, num_groups=groups,
                    num_frames=1, pil300k_poni="", pil300k_mask="", eig1m_poni="", eig1m_mask="",
                    gc_group=gc, air_group=air, empty_group=empty, asaxs_pairs=pairs)


def test_builder_check_lets_a_solid_use_the_air_or_empty_group_as_solvent() -> None:
    assert _group_role_problems(_task([AsaxsPair("film", 4, 2)])) == []  # solvent = Air
    assert _group_role_problems(_task([AsaxsPair("tape", 4, 3)])) == []  # solvent = Empty (holder)
    assert any("GC" in p for p in _group_role_problems(_task([AsaxsPair("x", 4, 1)])))  # GC never a solvent
    assert any("sample group 2" in p for p in _group_role_problems(_task([AsaxsPair("x", 2, 4)])))


def _args(**groups) -> argparse.Namespace:
    base = dict(sample_group=None, air_group=2, empty_group=3, water_group=None, gc_group=1,
                asaxs_extraction_plan=None, asaxs_pair=[], capillary_thickness=0.1, gc_thickness=0.1055)
    base.update(groups)
    return argparse.Namespace(**base)


def test_reduction_accepts_solvent_equal_to_air_or_empty_but_not_gc() -> None:
    recipes = seq.extraction_recipes(_args(asaxs_pair=["film:4:2", "tape:5:3"]))
    assert [(r.output_name, r.water_group) for r in recipes] == [("film", 2), ("tape", 3)]
    seq.validate_asaxs_group_roles(_args(sample_group=4, water_group=2))
    seq.validate_asaxs_group_roles(_args(sample_group=4, water_group=3))
    with pytest.raises(ValueError, match="gc"):
        seq.extraction_recipes(_args(asaxs_pair=["bad:4:1"]))
    with pytest.raises(ValueError, match="overlap"):
        seq.validate_asaxs_group_roles(_args(sample_group=4, water_group=1))
    with pytest.raises(ValueError, match="overlap"):
        seq.validate_asaxs_group_roles(_args(sample_group=2))


def _avg(group: int, intensity: float) -> seq.GroupAverage:
    q = np.linspace(0.01, 0.3, 5)
    return seq.GroupAverage(0, group, q, 10.0, np.full(5, intensity), np.full(5, 0.1), 1, 1, 0, [0], [], intensity, 1.0)


def test_solid_with_air_as_solvent_gives_sample_minus_air() -> None:
    lookup = seq.group_lookup([_avg(2, 3.0), _avg(3, 5.0), _avg(4, 10.0)])  # air, empty holder, solid
    record = seq.build_final_record(0, lookup, _args(sample_group=4, water_group=2, gc_group=None), None)
    np.testing.assert_allclose(record.final_before_fluorescence, 10.0 - 3.0)
    record = seq.build_final_record(0, lookup, _args(sample_group=4, water_group=3, gc_group=None), None)
    np.testing.assert_allclose(record.final_before_fluorescence, 10.0 - 5.0)


def test_saxs_only_hides_energies_and_uses_one(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    window._set_reduction_mode("asaxs")
    window.energy_spin.setValue(20)
    window.raw_folder_edit.setText(str(tmp_path / "solid"))

    window._set_reduction_mode("saxs")
    app.processEvents()
    assert window.energy_spin.isHidden() and window.energy_label.isHidden()
    assert not window.saxs_energy_note.isHidden()
    assert window.energy_spin.value() == 1
    assert window.builder_task().num_energies == 1
    assert window.solid_sample_hint.isHidden()

    window._set_reduction_mode("asaxs")
    assert not window.energy_spin.isHidden()
    assert window.energy_spin.value() == 20  # the ASAXS count comes back
    assert window.builder_task().num_energies == 20

    # An old SAXS task saved with several energies is edited as 1 energy.
    window._set_reduction_mode("saxs")
    window.energy_spin.setValue(7)
    window._apply_energy_rule()
    assert window.energy_spin.value() == 1
    window.close()


def test_saxs_only_asks_for_one_sample_name_not_pairs(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    window.raw_folder_edit.setText(str(tmp_path / "film"))
    window._set_pair_rows([("Au", "5", "4", "")])
    window._set_reduction_mode("asaxs")
    assert not window.pair_panel.isHidden() and window.saxs_name_panel.isHidden()

    window._set_reduction_mode("saxs")
    assert window.pair_panel.isHidden() and window.group_roles_box.isHidden()
    assert not window.saxs_name_panel.isHidden()
    window.saxs_name_edit.setText("AuNP_film")
    task = window.builder_task()
    assert task.xanos_output_name() == "AuNP_film"
    assert [(p.sample_group, p.solvent_group) for p in task.asaxs_pairs] == [(0, 0)]

    window.saxs_name_edit.clear()
    assert window.builder_task().asaxs_pairs == []  # queue check then asks for the name

    # The ASAXS pairs are kept while SAXS is shown, and a SAXS task loads into the name field.
    window._set_reduction_mode("asaxs")
    assert window.builder_task().asaxs_pairs and window.pair_table.rowCount() > 0
    rows_before = window.pair_table.rowCount()
    window.saxs_name_edit.clear()
    window.populate_builder_from_task(task)
    assert window.reduction_mode_combo.currentData() == "saxs"
    assert window.saxs_name_edit.text() == "AuNP_film"
    assert window.pair_table.rowCount() == rows_before  # no "0, 0" rows pushed into the ASAXS table
    window.close()


def test_saxs_name_from_settings_saved_before_the_name_field(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    payload = window.builder_settings_payload()
    payload.update(reduction_mode="saxs", pairs=[{"output_name": "old_saxs", "sample_group": "", "solvent_group": ""}])
    payload.pop("saxs_output_name")
    window.apply_builder_settings(payload)
    assert window.saxs_name_edit.text() == "old_saxs"
    assert window.builder_task().xanos_output_name() == "old_saxs"
    window.close()


def test_saxs_only_names_each_group(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    window._set_reduction_mode("saxs")
    window.group_spin.setValue(4)
    window.saxs_name_edit.setText("AuNP_series")
    table = window.saxs_group_table
    assert table.rowCount() == 4
    assert [table.item(row, 0).text() for row in range(4)] == ["1", "2", "3", "4"]
    assert window.builder_task().saxs_group_names == []  # nothing named yet

    table.item(1, 1).setText("water")
    table.item(2, 1).setText("AuNP 10nm")
    app.processEvents()

    assert table.item(1, 2).text() == "AuNP_series_002_water_final.dat"
    assert table.item(2, 2).text() == "AuNP_series_003_AuNP_10nm_final.dat"
    assert table.item(3, 2).text() == "AuNP_series_004_final.dat"
    task = window.builder_task()
    assert task.saxs_group_names == ["", "water", "AuNP 10nm", ""]
    assert task.saxs_group_name_map() == {2: "water", 3: "AuNP 10nm"}

    # Fewer groups hide the extra names but keep them; more groups bring them back.
    window.group_spin.setValue(2)
    assert table.rowCount() == 2 and window.builder_task().saxs_group_names == ["", "water"]
    window.group_spin.setValue(4)
    assert table.item(2, 1).text() == "AuNP 10nm"

    # Saved with the builder settings, and loaded back with a queued task.
    window.save_builder_settings()
    other = dashboard.DashboardWindow()
    assert other.saxs_group_table.item(2, 1).text() == "AuNP 10nm"
    other.set_saxs_group_names([])
    other.populate_builder_from_task(task)
    assert other.builder_task().saxs_group_names == ["", "water", "AuNP 10nm", ""]

    # ASAXS tasks carry no SAXS group names.
    window._set_reduction_mode("asaxs")
    assert window.builder_task().saxs_group_names == []
    window.close()
    other.close()
