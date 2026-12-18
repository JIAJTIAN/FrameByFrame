"""Monitor offset: block fits, the b = b0 - a*c fit, checks, warnings, analysis.h5 record."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from aswaxs_live.reduction import monitor_offset as mo


def _table(b0=395.0, c=218.0, transmissions=(1.0, 0.55, 0.5, 0.45, 0.4, 0.35), energies=4, frames=20,
           beam_step=True, noise=1.0, settings=None, seed=0) -> mo.MonitorTable:
    """W = t_g * B + b0 and M = 1.1 * B + c, with the beam B dropping partway through each block."""
    rng = np.random.default_rng(seed)
    path, seq, energy, group, monitor, reference, setting = [], [], [], [], [], [], []
    index = 0
    for e in range(1, energies + 1):
        for g, t in enumerate(transmissions, start=1):
            for f in range(frames):
                beam = 20000.0 * (1.0 if not beam_step or f < frames // 2 else 0.6) * (1 - 0.05 * e)
                index += 1
                path.append(f"S_{index:04d}.h5")
                seq.append(index)
                energy.append(e)
                group.append(g)
                monitor.append(t * beam + b0 + rng.normal(0, noise))
                reference.append(1.1 * beam + c + rng.normal(0, noise))
                setting.append(settings(e) if settings else "WPDS 5/2, MonitorS 2/2")
    return mo.MonitorTable(path, np.asarray(seq), np.asarray(energy), np.asarray(group), np.asarray(monitor), np.asarray(reference), setting)


def test_recovers_both_offsets_from_beam_steps() -> None:
    result = mo.measure_monitor_offset(_table(), mode=mo.MODE_AUTO)
    fit = result.settings[0]
    assert fit.status == mo.STATUS_FITTED and fit.passes
    assert fit.b0 == pytest.approx(395.0, abs=5.0)
    assert fit.c == pytest.approx(218.0, abs=5.0)
    assert len(fit.used_blocks) == 24
    assert result.source == "fit" and result.applied == {fit.setting: fit.b0}
    assert set(result.offset_map()) == set(result.table.path)


def test_stable_beam_is_not_measurable_and_not_an_error() -> None:
    result = mo.measure_monitor_offset(_table(beam_step=False), mode=mo.MODE_AUTO)
    assert result.settings[0].status == mo.STATUS_STABLE
    assert result.applied == {} and result.source == "none" and result.offset_map() == {}


def test_one_position_has_no_slope_spread() -> None:
    result = mo.measure_monitor_offset(_table(transmissions=(0.5,)), mode=mo.MODE_AUTO)
    assert result.settings[0].status == mo.STATUS_UNDETERMINED
    assert result.applied == {}


def test_auto_refuses_an_insignificant_offset() -> None:
    result = mo.measure_monitor_offset(_table(b0=2.0, noise=20.0), mode=mo.MODE_AUTO)
    fit = result.settings[0]
    assert fit.status == mo.STATUS_FITTED and not fit.passes
    assert result.applied == {}


def test_manual_and_off_modes() -> None:
    table = _table()
    manual = mo.measure_monitor_offset(table, mode=mo.MODE_MANUAL, manual_value=300.0)
    assert manual.source == "manual" and set(manual.applied.values()) == {300.0}
    off = mo.measure_monitor_offset(table, mode=mo.MODE_OFF)
    assert off.applied == {} and off.settings[0].status == mo.STATUS_FITTED  # still measured and recorded
    with pytest.raises(ValueError):
        mo.measure_monitor_offset(table, mode="sometimes")


def test_each_gain_setting_gets_its_own_b0() -> None:
    first = _table(b0=395.0, energies=4, settings=lambda e: "WPDS 5/2, MonitorS 2/2")
    second = _table(b0=150.0, energies=4, settings=lambda e: "WPDS 4/2, MonitorS 2/2", seed=1)
    table = mo.MonitorTable(
        first.path + [p.replace("S_", "T_") for p in second.path],
        np.concatenate([first.sequence_index, second.sequence_index + 10000]),
        np.concatenate([first.energy_index, second.energy_index + 4]),
        np.concatenate([first.group_index, second.group_index]),
        np.concatenate([first.monitor, second.monitor]),
        np.concatenate([first.reference, second.reference]),
        first.setting + second.setting,
    )
    result = mo.measure_monitor_offset(table, mode=mo.MODE_AUTO)
    assert result.applied["WPDS 5/2, MonitorS 2/2"] == pytest.approx(395.0, abs=5.0)
    assert result.applied["WPDS 4/2, MonitorS 2/2"] == pytest.approx(150.0, abs=5.0)


def test_warning_names_the_fraction_and_the_fake_trend() -> None:
    groups = {2: "sample", 3: "solvent"}
    applied = mo.measure_monitor_offset(_table(), mode=mo.MODE_AUTO, report_groups=groups)
    assert len(applied.warnings) == 1
    text = applied.warnings[0]
    assert "~39" in text and "not beam" in text and "corrected with b0 from this run's fit" in text
    assert "sample +" in text or "sample -" in text
    off = mo.measure_monitor_offset(_table(), mode=mo.MODE_OFF, report_groups=groups)
    assert "Maybe check the monitor offset" in off.warnings[0]
    small = mo.measure_monitor_offset(_table(b0=20.0), mode=mo.MODE_AUTO, report_groups=groups)
    assert small.warnings == []  # 20 counts is under 1 % of these monitors


def test_floor_rejects_frames_at_the_offset() -> None:
    assert mo.corrected_monitor_ok(1000.0, 395.0)
    assert not mo.corrected_monitor_ok(420.0, 395.0)  # 25 counts left, floor 39.5
    assert mo.corrected_monitor_ok(5.0, 0.0)


def test_record_round_trip(tmp_path) -> None:
    path = tmp_path / "analysis.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("entry/process_01_reduction")
    result = mo.measure_monitor_offset(_table(), mode=mo.MODE_AUTO, report_groups={2: "sample"})
    mo.write_monitor_linearity(path, "/entry/process_01_reduction", result)
    stored = mo.read_monitor_linearity(path)
    assert stored is not None and stored.mode == "auto" and stored.source == "fit"
    assert stored.settings[0]["b0_applied"] == pytest.approx(result.settings[0].b0)
    assert stored.blocks["a"].size == 24 and stored.frames["monitor"].size == 24 * 20
    assert stored.warnings == result.warnings
    assert mo.read_monitor_linearity(tmp_path / "missing.h5") is None


# ---- reduction, queue and Task Builder (6.21.0) ------------------------------------------

from pathlib import Path  # noqa: E402

from aswaxs_live.reduction import aswaxs_sequence as core  # noqa: E402
from aswaxs_live.reduction.stage_markers import record_differences, reduction_input_record  # noqa: E402
from aswaxs_live.workflows import queue  # noqa: E402
from aswaxs_live.workflows.task import TaskSpec  # noqa: E402


def _curve(sequence: int, monitor: float, offset: float, intensity: float = 1000.0) -> core.FrameCurve:
    q = np.linspace(0.01, 0.5, 50)
    values = np.full_like(q, intensity)
    normalized, error = core.normalize_by_monitor(values, np.sqrt(values), monitor, offset)
    item = core.ManifestItem(sequence, 1, 1, sequence, Path(f"f{sequence}.h5"))
    return core.FrameCurve(item, 12.0, monitor, q, values, np.sqrt(values), float(intensity), normalized, error, monitor_offset=offset)


def test_frames_are_normalized_by_monitor_minus_b0() -> None:
    normalized, error = core.normalize_by_monitor(np.array([1000.0]), np.array([10.0]), 2395.0, 395.0)
    assert normalized[0] == pytest.approx(0.5) and error[0] == pytest.approx(0.005)
    args = core.build_parser().parse_args(["--poni", "a", "--mask", "b"])
    assert args.monitor_offset_mode == "off" and args.monitor_reference_key == "MonitorS"
    args.monitor_offset_map = {str(Path("f1.h5")): 395.0}
    assert core.frame_monitor_offset(args, Path("f1.h5")) == 395.0 and core.frame_monitor_offset(args, Path("f2.h5")) == 0.0


def test_a_frame_at_the_offset_is_rejected_with_a_reason() -> None:
    # 420 is inside the 6.16 monitor band (0.7 x the median 600) but only 25 counts above b0 (floor 39.5).
    curves = [_curve(index, 600.0, 395.0) for index in range(1, 6)] + [_curve(6, 420.0, 395.0)]
    average = core.average_groups(curves, 3.5)[0]
    assert 6 in average.dropped_sequence_indices
    assert average.rejection_reasons[6] == mo.REJECT_REASON
    assert average.avg_intensity[0] == pytest.approx(1000.0 / 205.0)
    assert np.all(np.isfinite(curves[-1].normalized_intensity))  # kept finite for the frame displays


def _qtask(**extra) -> TaskSpec:
    base = dict(task_name="t", raw_folder="", output_dir="out", num_energies=1, num_groups=1, num_frames=1,
                pil300k_poni="a.poni", pil300k_mask="a.npy", eig1m_poni="b.poni", eig1m_mask="b.npy")
    base.update(extra)
    return TaskSpec(**base)


def test_queue_flags_records_and_old_tasks() -> None:
    payload = queue.task_to_json(_qtask())
    del payload["monitor_offset_mode"]
    old = queue.task_from_json(payload)
    assert old.monitor_offset_mode == "off"
    assert "--monitor-offset-mode" not in queue._detector_batch_command(old, "Eig1M", "b.poni", "b.npy", Path("out"), 1)
    new = _qtask()
    assert new.monitor_offset_mode == "auto"
    cmd = queue._detector_batch_command(new, "Eig1M", "b.poni", "b.npy", Path("out"), 1)
    assert cmd[cmd.index("--monitor-offset-mode") + 1] == "auto" and "--monitor-offset" not in cmd
    manual = _qtask(monitor_offset_mode="manual", eig1m_monitor_offset=395.0, pil300k_monitor_offset=12.0)
    cmd = queue._detector_batch_command(manual, "Eig1M", "b.poni", "b.npy", Path("out"), 1)
    args = core.build_parser().parse_args(["--poni", "a", "--mask", "b"] + cmd[cmd.index("--monitor-offset-mode"):cmd.index("--monitor-offset-mode") + 6])
    assert (args.monitor_offset_mode, args.monitor_offset, args.monitor_reference_key) == ("manual", 395.0, "MonitorS")

    base = dict(raw_files=[], dataset_path="d", poni=__file__, mask=__file__, npt=10, unit="q", monitor_key="WPDS",
                num_energies=1, num_groups=1, num_frames=1, outlier_zmax=3.5, delta_energy_percent=1e-3)
    assert "monitor_offset" not in reduction_input_record(**base, monitor_offset=None)  # old files still match
    stored = reduction_input_record(**base)
    current = reduction_input_record(**base, monitor_offset=mo.record_settings("auto", "MonitorS", 0.0, 8, 1.3))
    assert record_differences("Eig1M reduction", stored, current) == [
        "Eig1M reduction: file used monitor offset off, task says auto (reference MonitorS); redo analysis to apply"
    ]
    # The queue's record and the reducer's record agree for the same settings.
    reducer_args = core.build_parser().parse_args(["--poni", "a", "--mask", "b", "--monitor-offset-mode", "auto"])
    assert core.monitor_offset_record_from_args(reducer_args) == mo.record_settings("auto", "MonitorS", 0.0, 8, 1.3)


def test_task_builder_controls_round_trip(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    assert window.monitor_offset_combo.currentData() == "auto"
    assert not window.eig_monitor_offset_spin.isEnabled()
    window.monitor_offset_combo.setCurrentIndex(window.monitor_offset_combo.findData("manual"))
    assert window.eig_monitor_offset_spin.isEnabled()
    window.eig_monitor_offset_spin.setValue(395.0)
    task = window.builder_task()
    assert (task.monitor_offset_mode, task.eig1m_monitor_offset, task.monitor_reference_key) == ("manual", 395.0, "MonitorS")
    window.monitor_offset_combo.setCurrentIndex(window.monitor_offset_combo.findData("off"))
    window.populate_builder_from_task(task)
    assert window.monitor_offset_combo.currentData() == "manual" and window.eig_monitor_offset_spin.value() == 395.0
    window.close()


def test_review_window_shows_the_stored_fit(tmp_path) -> None:
    from aswaxs_live.app.monitor_offset_view import MonitorOffsetDialog
    from aswaxs_live.app.qt import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    task = _qtask(output_dir=str(tmp_path), detector_mode="waxs")
    path = task.detector_analysis_h5_path("Eig1M")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_group("entry/process_01_reduction")
    result = mo.measure_monitor_offset(_table(), mode=mo.MODE_AUTO, monitor_key="WPDS", report_groups={2: "s1"})
    mo.write_monitor_linearity(path, "/entry/process_01_reduction", result)
    dialog = MonitorOffsetDialog(task)
    text = dialog.info_label.text()
    assert "b0 = 39" in text and "Applied in this reduction: <b>39" in text and "Warning" in text
    assert len(dialog.offset_plot.listDataItems()) == 2  # blocks + the b0 - a*c line
    assert len(dialog.line_plot.listDataItems()) == 2 * 24  # points + line per block
    dialog.close()
