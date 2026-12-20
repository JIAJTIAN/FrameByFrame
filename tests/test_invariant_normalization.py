"""Invariant normalization of the final sample curve: each energy scaled to the first energy's invariant,
I_norm(E) = I(E) * (CF_1 Q*_1) / (CF_E Q*_E), Q* = integral of q^2 I(q) dq. The absolute scale is kept."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
import pytest

from aswaxs_live.reduction import aswaxs_sequence as core
from aswaxs_live.reduction import invariant as inv
from aswaxs_live.workflows.queue import _stitched_asaxs_settings, task_corrections_record, task_from_json, task_to_json
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec


# ---- the integral ------------------------------------------------------------------

def test_invariant_of_a_flat_curve_is_q_cubed_over_three() -> None:
    q = np.linspace(0.0, 1.0, 1001)
    whole = inv.compute_invariant(q, np.ones_like(q))
    assert whole.value == pytest.approx(1.0 / 3.0, rel=1e-5)
    assert (whole.q_min, whole.q_max, whole.points) == (0.0, 1.0, 1001)
    clipped = inv.compute_invariant(q, np.ones_like(q), q_range=(0.5, 2.0))
    assert clipped.value == pytest.approx((1.0 - 0.125) / 3.0, rel=1e-5)
    assert (clipped.q_min, clipped.q_max) == (0.5, 1.0)


def test_invariant_uncertainty_from_the_point_errors() -> None:
    q = np.array([0.0, 1.0, 2.0])
    result = inv.compute_invariant(q, np.array([5.0, 1.0, 1.0]), np.ones(3))
    # trapezoid weights 0.5, 1, 0.5 on q^2 I: sigma = sqrt((1*1*1)^2 + (0.5*4*1)^2)
    assert result.value == pytest.approx(0.5 * (0 + 1) + 0.5 * (1 + 4))
    assert result.sigma == pytest.approx(np.sqrt(5.0))


def test_invariant_skips_nan_points_and_sorts_q() -> None:
    q = np.array([1.0, 0.0, 0.5, 0.75])
    intensity = np.array([1.0, 1.0, 1.0, np.nan])
    result = inv.compute_invariant(q, intensity)
    assert result.points == 3
    assert result.value == pytest.approx(0.5 * (0 + 0.25) * 0.5 + 0.5 * (0.25 + 1.0) * 0.5)


def test_invariant_skips_negative_and_zero_points() -> None:
    q = np.linspace(0.01, 0.5, 50)
    intensity = np.ones_like(q)
    bad = np.zeros(q.size, dtype=bool)
    bad[[3, 20, 21, 49]] = True
    intensity[bad] = [-5.0, 0.0, -1e-3, -2.0]  # subtraction noise at high q
    result = inv.compute_invariant(q, intensity)
    expected = inv.compute_invariant(q[~bad], intensity[~bad])
    assert result.value == pytest.approx(expected.value)
    assert (result.points, result.skipped) == (46, 4)
    assert result.q_max == pytest.approx(q[48])


def test_invariant_refuses_a_window_without_positive_data() -> None:
    q = np.linspace(0.01, 0.5, 50)
    with pytest.raises(inv.InvariantError, match="fewer than 2"):
        inv.compute_invariant(q, np.ones_like(q), q_range=(1.0, 2.0))
    with pytest.raises(inv.InvariantError, match="fewer than 2 positive"):
        inv.compute_invariant(q, -np.ones_like(q))


def _inv(value: float, sigma: float) -> "inv.Invariant":
    return inv.Invariant(value=value, sigma=sigma, q_min=0.0, q_max=1.0, points=10)


def test_reference_factors_scale_every_curve_to_the_first_absolute_invariant() -> None:
    invariants = [_inv(4.0, 0.4), _inv(2.0, 0.2), _inv(8.0, 0.0)]
    factors = inv.reference_factors(invariants, [1.0, 1.0, 1.0])
    assert [f for f, _ in factors] == pytest.approx([1.0, 2.0, 0.5])
    assert factors[0][1] == 0.0  # the first curve is the reference: unchanged, no added error
    assert factors[1][1] == pytest.approx(np.sqrt(0.1**2 + 0.1**2))
    # CF / thickness per energy: the absolute invariants are matched, CF_1 Q*_1 / (CF_E Q*_E)
    with_cf = inv.reference_factors(invariants, [20.0, 10.0, 20.0])
    assert [f for f, _ in with_cf] == pytest.approx([1.0, 4.0, 0.5])
    # a CF missing anywhere: unscaled curves are matched instead
    assert [f for f, _ in inv.reference_factors(invariants, [20.0, None, 20.0])] == pytest.approx([1.0, 2.0, 0.5])


def test_rescale_multiplies_and_adds_the_factor_uncertainty() -> None:
    intensity, sigma = inv.rescale(np.array([4.0]), np.array([0.4]), 2.0, 0.05)
    assert intensity[0] == pytest.approx(8.0)
    assert sigma[0] == pytest.approx(2.0 * np.sqrt(0.4**2 + (4.0 * 0.05) ** 2))


# ---- in the reduction ----------------------------------------------------------------

Q = np.geomspace(0.005, 2.5, 400)


def _average(energy: int, group: int, intensity: np.ndarray, energy_kev: float) -> core.GroupAverage:
    return core.GroupAverage(
        energy_index=energy, group_index=group, q=Q, energy_kev=energy_kev,
        avg_intensity=intensity, avg_error=np.abs(intensity) * 1e-3 + 1e-9, frame_count=10, kept_count=10,
        dropped_count=0, kept_sequence_indices=[], dropped_sequence_indices=[], avg_total_intensity=1.0, avg_monitor_value=1.0,
    )


def _averages() -> list[core.GroupAverage]:
    """Three energies; the particle signal drops by 10 % per energy towards the edge (the ASAXS signal)."""
    rows = []
    solvent = 1e-3 * (1 + np.exp(-((Q - 2.0) / 0.3) ** 2))
    for energy, kev in ((1, 11.90), (2, 11.85), (3, 11.80)):  # index 3 is the lowest energy
        particles = (1.0 - 0.1 * (3 - energy)) * 1e-2 / (1 + (Q * 40) ** 4)
        rows += [_average(energy, 4, solvent, kev), _average(energy, 5, solvent + particles, kev)]
    return rows


def _args(**extra) -> argparse.Namespace:
    args = core.build_parser().parse_args(["--poni", "x.poni", "--mask", "x.msk", "--asaxs-pair", "Au:5:4"])
    args.solvent_scale_mode = "fixed"
    args.solvent_scale = 1.0
    for key, value in extra.items():
        setattr(args, key, value)
    return args


def _outputs(args) -> list[core.FinalOutput]:
    averages = _averages()
    return [o for r in core.extraction_recipes(args) for o in core.final_outputs_for_recipe(averages, args, Path("."), r, write_text=False)]


def _component(output: core.FinalOutput, name: str) -> np.ndarray:
    return output.component_columns[output.component_names.index(name)]


def test_off_by_default_leaves_the_outputs_as_before() -> None:
    for output in _outputs(_args()):
        assert "I_before_invariant" not in output.component_names
        assert not any(key.startswith("invariant_") for key in output.metadata)


def test_every_energy_is_scaled_to_the_first_energy_invariant() -> None:
    outputs = sorted(_outputs(_args(invariant_normalization=True)), key=lambda o: o.energy_index)
    assert len(outputs) == 3
    first_before = _component(outputs[0], "I_before_invariant")
    first = inv.compute_invariant(Q, first_before)
    assert np.allclose(outputs[0].I, first_before)  # the first energy keeps its curve and scale
    assert np.allclose(outputs[0].sigma_I, _component(outputs[0], "I_before_invariant_err"))
    for output in outputs:
        before = _component(output, "I_before_invariant")
        own = inv.compute_invariant(Q, before, _component(output, "I_before_invariant_err"))
        factor = first.value / own.value
        assert np.allclose(output.I, before * factor)
        assert output.metadata["invariant_Q"] == pytest.approx(own.value)
        assert output.metadata["invariant_scale"] == pytest.approx(factor)
        assert output.metadata["invariant_reference_energy_index"] == 1  # first measured, not the lowest energy
        assert output.metadata["invariant_reference_energy_kev"] == pytest.approx(11.90)
        assert output.metadata["invariant_status"] == "ok"
        assert output.metadata["invariant_points_skipped"] == own.skipped
        assert (output.metadata["invariant_q_min_used"], output.metadata["invariant_q_max_used"]) == pytest.approx((Q[0], Q[-1]))
        assert inv.compute_invariant(Q, output.I).value == pytest.approx(first.value, rel=1e-9)


def test_invariant_is_taken_after_the_solvent_and_fluorescence_subtraction() -> None:
    args = _args(invariant_normalization=True, subtract_fluorescence=True, fluorescence_level=1e-9)
    for output in _outputs(args):
        particles = (1.0 - 0.1 * (3 - output.energy_index)) * 1e-2 / (1 + (Q * 40) ** 4) - 1e-9  # sample - solvent - fluorescence
        assert output.metadata["invariant_Q"] == pytest.approx(inv.compute_invariant(Q, particles).value, rel=1e-9)


def test_custom_q_window_gives_every_curve_the_first_energy_invariant_there() -> None:
    outputs = sorted(_outputs(_args(invariant_normalization=True, invariant_q_range=[0.01, 0.5])), key=lambda o: o.energy_index)
    first = inv.compute_invariant(Q, outputs[0].I, q_range=(0.01, 0.5)).value
    for output in outputs:
        assert inv.compute_invariant(Q, output.I, q_range=(0.01, 0.5)).value == pytest.approx(first, rel=1e-9)
        assert output.metadata["invariant_q_range_requested"] == [0.01, 0.5]


def test_failed_invariant_leaves_the_sample_unnormalized_and_says_why(capsys) -> None:
    outputs = _outputs(_args(invariant_normalization=True, invariant_q_range=[5.0, 6.0]))
    for output in outputs:
        assert np.allclose(output.I, _component(output, "I_final"))
        assert "I_before_invariant" not in output.component_names
        assert output.metadata["invariant_status"].startswith("failed")
        assert "invariant_Q" not in output.metadata and "invariant_scale" not in output.metadata
    assert "WARNING: invariant normalization" in capsys.readouterr().out


# ---- in the HDF5, the XAnoS export and the viewer ---------------------------------------

def test_xanos_headers_and_viewer_keep_the_cf_of_the_normalized_sample(tmp_path) -> None:
    from aswaxs_live.reduction.xanos_export import _xanos_header_rows
    from aswaxs_live.tools.iq_viewer.viewer import group_row_cf_thickness

    outputs = _outputs(_args(invariant_normalization=True, gc_group=None))
    for output in outputs:  # a CF as if a GC had been measured
        output.metadata.update(xanos_calibration_factor=50.0, sample_thickness=0.15)
    path = tmp_path / "analysis.h5"
    core._write_named_asaxs_outputs(path, outputs)
    with h5py.File(path, "r") as handle:
        sample = handle["/entry/asaxs_outputs/Au/corrected_I_q_E"]
        ordered = sorted(outputs, key=lambda o: o.energy_index)
        assert np.allclose(sample["invariant_Q"][()], [o.metadata["invariant_Q"] for o in ordered])
        assert np.allclose(sample["invariant_scale"][()], [o.metadata["invariant_scale"] for o in ordered])
        assert all(row["CF"] == 50.0 and row["Thickness"] == 0.15 for row in _xanos_header_rows(handle, sample, 3))
        assert group_row_cf_thickness(sample, 0) == (50.0, 0.15)
        solvent = handle["/entry/asaxs_outputs/Au/references/solvent"]
        assert _xanos_header_rows(handle, solvent, 3)[0]["CF"] == 50.0
        assert group_row_cf_thickness(solvent, 0) == (50.0, 0.15)
        assert handle["/entry/asaxs_outputs/Au/metadata/invariant_status"][()].decode() == "ok"


def test_failed_invariant_is_a_task_warning(tmp_path) -> None:
    path = tmp_path / "analysis.h5"
    core._write_named_asaxs_outputs(path, _outputs(_args(invariant_normalization=True, invariant_q_range=[5.0, 6.0])))
    warnings = inv.read_invariant_warnings(path)
    assert len(warnings) == 1 and warnings[0].startswith("invariant normalization: Au not normalized")


# ---- task settings ---------------------------------------------------------------------

def _task(**extra) -> TaskSpec:
    return TaskSpec("t", "raw", "out", 3, 5, 10, "", "", "", "", asaxs_pairs=[AsaxsPair("Au", 5, 4)], **extra)


def test_task_settings_default_off_and_q_0003_to_015() -> None:
    task = _task()
    assert task.invariant_settings() == {"invariant_normalization": False, "invariant_q_range": [0.003, 0.15]}
    assert _task(invariant_whole_q=True).invariant_settings()["invariant_q_range"] is None
    assert "invariant_normalization" not in task_corrections_record(task, "stitching", None)
    custom = _task(invariant_normalization=True, invariant_whole_q=False, invariant_q_min=0.4, invariant_q_max=0.02)
    assert custom.invariant_settings()["invariant_q_range"] == [0.02, 0.4]
    assert task_corrections_record(custom, "stitching", None)["invariant_normalization"] == custom.invariant_settings()
    payload = task_to_json(custom)
    assert task_from_json(payload).invariant_settings() == custom.invariant_settings()
    for key in [key for key in payload if key.startswith("invariant_")]:
        del payload[key]
    assert task_from_json(payload).invariant_normalization is False
    payload["invariant_reference"] = "lowest"  # written by the first, uncommitted build
    assert task_from_json(payload).invariant_normalization is False


def test_stitched_settings_carry_the_invariant_options() -> None:
    settings = _stitched_asaxs_settings(_task(invariant_normalization=True))
    assert (settings.invariant_normalization, settings.invariant_q_range) == (True, [0.003, 0.15])
    assert not hasattr(settings, "invariant_reference")


# ---- Task Builder panel ---------------------------------------------------------------------

def test_builder_panel_round_trip_and_explanations(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    panel = window.invariant_panel
    assert panel.settings()["invariant_normalization"] is False
    assert not panel.q_min_spin.isEnabled()  # off: nothing to edit
    panel.enable_check.setChecked(True)
    assert not panel.whole_q_check.isChecked()  # default window 0.003-0.15
    assert (panel.q_min_spin.value(), panel.q_max_spin.value()) == (0.003, 0.15)
    assert panel.q_min_spin.isEnabled() and panel.q_max_spin.isEnabled()
    panel.whole_q_check.setChecked(True)
    assert not panel.q_min_spin.isEnabled()
    panel.whole_q_check.setChecked(False)
    panel.q_min_spin.setValue(0.02)
    panel.q_max_spin.setValue(0.4)
    assert not hasattr(panel, "reference_combo")
    task = window.builder_task()
    assert task.invariant_settings() == {"invariant_normalization": True, "invariant_q_range": [0.02, 0.4]}
    panel.set_settings({})
    assert panel.settings()["invariant_normalization"] is False and not panel.whole_q_check.isChecked()
    assert (panel.q_min_spin.value(), panel.q_max_spin.value()) == (0.003, 0.15)
    panel.set_settings(task_to_json(task))
    assert window.builder_task().invariant_settings() == task.invariant_settings()
    # explanations under the cursor
    assert "after" in panel.enable_check.toolTip() and "Q*" in panel.enable_check.toolTip()
    assert "q²" in panel.whole_q_check.toolTip()
    assert "negative" in panel.enable_check.toolTip() and "0.003" in panel.q_min_spin.toolTip()
    tip = panel.enable_check.toolTip()
    assert "first energy" in tip and "f′" in tip and "absolute" in tip and "CF = 1" not in tip
    assert panel.q_min_spin.toolTip() and panel.q_max_spin.toolTip()
    window.reduction_mode_combo.setCurrentIndex(window.reduction_mode_combo.findData("saxs"))
    assert panel.isHidden()
    window.close()


# ---- end to end on the stitched (SAXS+WAXS) path ---------------------------------------------

def test_stitched_task_exports_the_normalized_sample_and_keeps_the_stage_curves(tmp_path) -> None:
    import dataclasses

    from aswaxs_live.reduction.stitching import write_stitched_asaxs_outputs
    from test_asaxs_reference_curves import SAMPLE, SOLVENT, _combined, _header, _settings

    (tmp_path / "plain").mkdir()
    plain_path = _combined(tmp_path / "plain")
    assert write_stitched_asaxs_outputs(plain_path, _settings((f"Au:{SAMPLE}:{SOLVENT}",)))
    with h5py.File(plain_path, "r") as handle:
        plain = handle["/entry/asaxs_outputs/Au/corrected_I_q_E/I"][()]
    path = _combined(tmp_path)
    settings = dataclasses.replace(_settings((f"Au:{SAMPLE}:{SOLVENT}",)), invariant_normalization=True)
    assert write_stitched_asaxs_outputs(path, settings)
    with h5py.File(path, "r") as handle:
        sample = handle["/entry/asaxs_outputs/Au/corrected_I_q_E"]
        q, normalized = sample["q"][()], sample["I"][()]
        absolute = sample["absolute_scale_factor"][()]  # CF / thickness of each energy
        stage = handle["/entry/process_02_background_subtraction/data/I_sample_corrected"][()]
        gc_stage = handle["/entry/process_03_glassy_carbon_normalization/data/I_sample_normalized"][()]
    assert np.allclose(stage, plain)  # stage records keep the curve before Q*
    assert np.allclose(gc_stage, stage)
    assert np.all(np.isfinite(absolute)) and np.ptp(absolute) > 0  # a GC CF per energy
    first = absolute[0] * inv.compute_invariant(q[0], plain[0]).value
    for row in range(len(plain)):
        own = absolute[row] * inv.compute_invariant(q[row], plain[row]).value
        assert np.allclose(normalized[row], plain[row] * first / own)
        assert absolute[row] * inv.compute_invariant(q[row], normalized[row]).value == pytest.approx(first, rel=1e-9)
    folder = tmp_path / "ASWAXS format" / "Au"
    sample_header = _header(folder / "energy_001_Au_final.dat")
    assert float(sample_header["CF"]) == pytest.approx(absolute[0] * 0.15) and float(sample_header["Thickness"]) == pytest.approx(0.15)
    solvent_header = _header(folder / "solvent" / "energy_001_Au_solvent.dat")
    assert float(solvent_header["CF"]) != 1.0 and float(solvent_header["Thickness"]) == pytest.approx(0.15)


def test_opening_a_task_in_the_builder_restores_its_invariant_options(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    task = _task(invariant_normalization=True, invariant_whole_q=False, invariant_q_min=0.03, invariant_q_max=0.3)
    window.populate_builder_from_task(task)
    assert window.builder_task().invariant_settings() == task.invariant_settings()
    assert dashboard._invariant_summary(task) == (
        "Invariant normalization: each energy scaled to the first energy's Q*, q 0.03-0.3 \u00c5\u207b\u00b9"
    )
    assert dashboard._invariant_summary(_task()) == "Invariant normalization: off"
    window.close()


def test_every_panel_control_reports_a_change() -> None:
    from aswaxs_live.app.invariant_panel import InvariantPanel
    from aswaxs_live.app.qt import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = InvariantPanel()
    seen = []
    panel.changed.connect(lambda: seen.append(1))
    panel.enable_check.setChecked(True)
    panel.whole_q_check.setChecked(True)  # default is unticked
    panel.q_min_spin.setValue(0.02)
    panel.q_max_spin.setValue(0.3)
    assert len(seen) == 4


def test_failed_invariant_warning_prints_on_a_windows_console(monkeypatch) -> None:
    import io
    import sys

    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")  # a redirected Windows console
    monkeypatch.setattr(sys, "stdout", console)
    outputs = _outputs(_args(invariant_normalization=True, invariant_q_range=[5.0, 6.0]))
    assert outputs[0].metadata["invariant_status"].startswith("failed")
    with pytest.raises(inv.InvariantError) as error:
        inv.compute_invariant(Q, -np.ones_like(Q), q_range=(0.01, 0.5))
    str(error.value).encode("ascii")


# ---- Kratky preview for choosing the Q* window -------------------------------------------

def _analysis_file(tmp_path, **extra) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "t_analysis.h5"
    core._write_named_asaxs_outputs(path, _outputs(_args(**extra)))
    return path


def test_kratky_preview_reads_the_curves_before_normalization(tmp_path) -> None:
    from aswaxs_live.app.kratky_preview import read_kratky_curves

    plain = read_kratky_curves(_analysis_file(tmp_path / "plain"))
    normalized = read_kratky_curves(_analysis_file(tmp_path / "normalized", invariant_normalization=True))
    assert list(plain) == ["Au"] and list(normalized) == ["Au"]
    a, b = plain["Au"], normalized["Au"]
    assert a.intensity.shape == (3, Q.size) and a.energy.shape == (3,)
    assert np.allclose(b.intensity, a.intensity, rtol=1e-6, equal_nan=True)  # Q* multiplied back


def test_kratky_window_summary_counts_skipped_points_and_the_tail() -> None:
    from aswaxs_live.app.kratky_preview import window_summary

    q = np.linspace(0.001, 0.3, 300)
    rows = np.vstack([np.exp(-((q - 0.02) / 0.01) ** 2) / q**2] * 2)  # q^2 I is a peak at 0.02
    rows[:, -10:] = -1.0
    full = window_summary(q, rows, (0.003, 0.3))
    assert full["skipped"] == 20 and full["points"] == 2 * int(np.count_nonzero(q >= 0.003)) - 20
    assert full["tail_percent"] < 1.0  # q^2 I has fallen back to ~0 at the window end
    short = window_summary(q, rows, (0.003, 0.02))
    assert short["tail_percent"] > 90.0  # window ends on the peak: Q* is cut off


def test_kratky_preview_dialog_sets_the_panel_window(tmp_path) -> None:
    from aswaxs_live.app.invariant_panel import InvariantPanel
    from aswaxs_live.app.qt import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = InvariantPanel()
    assert "Kratky" in panel.kratky_button.text() and "q²" in panel.kratky_button.toolTip()
    path = _analysis_file(tmp_path)
    panel.analysis_source = lambda: path
    panel.enable_check.setChecked(True)
    panel.whole_q_check.setChecked(True)
    dialog = panel.open_kratky_preview()
    assert dialog.selected_range() == pytest.approx((0.003, 0.15))
    assert len(dialog.curve_items) == 3
    low, high = dialog.region.getRegion()  # log10 q on a log axis
    assert (10**low, 10**high) == pytest.approx((0.003, 0.15))
    dialog.q_min_spin.setValue(0.01)
    dialog.region.setRegion((np.log10(0.01), np.log10(0.4)))
    assert dialog.selected_range() == pytest.approx((0.01, 0.4), rel=1e-3)
    assert "skipped" in dialog.summary_label.text() and "End the window lower" not in dialog.summary_label.text()
    dialog.accept()
    assert not panel.whole_q_check.isChecked()
    assert (panel.q_min_spin.value(), panel.q_max_spin.value()) == pytest.approx((0.01, 0.4), abs=1e-3)


def test_kratky_preview_without_an_analysis_file_says_how_to_get_one(tmp_path) -> None:
    from aswaxs_live.app.invariant_panel import InvariantPanel
    from aswaxs_live.app.qt import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = InvariantPanel()
    panel.analysis_source = lambda: tmp_path / "missing_analysis.h5"
    dialog = panel.open_kratky_preview()
    assert dialog.curve_items == [] and "Run the task" in dialog.summary_label.text()
    dialog.reject()
    assert (panel.q_min_spin.value(), panel.q_max_spin.value()) == (0.003, 0.15)


def test_dashboard_points_the_kratky_preview_at_the_task_analysis_file(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    assert window.invariant_panel.analysis_source() == window.builder_task().combined_h5_path()
    window.close()


def test_kratky_preview_warns_when_the_window_reaches_the_negative_tail(tmp_path) -> None:
    from aswaxs_live.app.kratky_preview import KratkyPreviewDialog
    from aswaxs_live.app.qt import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    path = _analysis_file(tmp_path, subtract_fluorescence=True, fluorescence_level=1e-6)  # I < 0 at high q
    dialog = KratkyPreviewDialog(path, (0.005, 2.5))
    assert "End the window lower" in dialog.summary_label.text()
    dialog.q_max_spin.setValue(0.05)
    assert "End the window lower" not in dialog.summary_label.text()
    dialog.close()
