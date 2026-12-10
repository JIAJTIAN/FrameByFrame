"""Manual energy offset on top of the Mono_Energy metadata (6.2.8)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from aswaxs_live.reduction import aswaxs_sequence as core
from aswaxs_live.workflows import queue
from aswaxs_live.workflows.task import TaskSpec

from test_online_frame_curves import _calibration, _engine, _items, _raw


def _offline(items, config, reuse: bool, offset_ev: float):
    args = argparse.Namespace(
        poni=config.pil300k_poni, mask=config.pil300k_mask, npt=config.npt, unit="q_A^-1",
        dataset_path=config.dataset_path, delta_energy_percent=1e-3, reuse_online_curves=reuse,
        energy_offset_ev=offset_ev,
    )
    return core.reduce_manifest_frames(items, args, "SPDS")


def test_offset_moves_energy_and_q(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    raws = [_raw(tmp_path, n, 12.0) for n in (1, 2)]
    plain = _offline(_items(raws), config, reuse=False, offset_ev=0.0)
    shifted = _offline(_items(raws), config, reuse=False, offset_ev=20.0)
    for a, b in zip(plain, shifted):
        assert a.energy_kev == 12.0 and b.energy_kev == 12.02
        np.testing.assert_allclose(b.q, a.q * 12.02 / 12.0, rtol=1e-6)  # q is proportional to E (pyFAI q is float32)
        np.testing.assert_allclose(b.intensity, a.intensity, rtol=1e-5)


def test_online_curves_are_still_reused_with_an_offset(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, errors, _exported = _engine(config)
    engine.reset_detector("Pil300K", "7")
    raws = [_raw(tmp_path, n, energy) for n, energy in ((1, 12.0), (2, 12.0), (3, 12.5))]
    for raw in raws:
        engine.process_file("Pil300K", str(raw), None)
    engine.finalize_plan("Pil300K", "7")
    assert not errors

    fresh = _offline(_items(raws), config, reuse=False, offset_ev=-15.0)
    reused = _offline(_items(raws), config, reuse=True, offset_ev=-15.0)
    assert all((c.timing_seconds or {}).get("reused_online") for c in reused)
    for a, b in zip(fresh, reused):
        assert a.energy_kev == b.energy_kev
        np.testing.assert_allclose(b.q, a.q, rtol=1e-6)
        np.testing.assert_allclose(b.intensity, a.intensity, rtol=1e-5)
    assert [round(c.energy_kev, 6) for c in reused] == [11.985, 11.985, 12.485]


def _task(**kw) -> TaskSpec:
    base = dict(task_name="t", raw_folder="", output_dir="out", num_energies=1, num_groups=1, num_frames=1,
                pil300k_poni="a.poni", pil300k_mask="a.npy", eig1m_poni="", eig1m_mask="")
    base.update(kw)
    return TaskSpec(**base)


def test_queue_passes_and_records_the_offset_only_when_set() -> None:
    plain = queue._detector_batch_command(_task(), "Pil300K", "a.poni", "a.npy", Path("out"), 1)
    assert "--energy-offset-ev" not in plain
    cmd = queue._detector_batch_command(_task(energy_offset_ev=-12.5), "Pil300K", "a.poni", "a.npy", Path("out"), 1)
    value = cmd[cmd.index("--energy-offset-ev") + 1]
    assert core.build_parser().parse_args(["--poni", "a", "--mask", "b", "--energy-offset-ev", value]).energy_offset_ev == -12.5

    from aswaxs_live.reduction.stage_markers import reduction_input_record

    base = dict(raw_files=[], dataset_path="d", poni=__file__, mask=__file__, npt=10, unit="q", monitor_key="SPDS",
                num_energies=1, num_groups=1, num_frames=1, outlier_zmax=3.5, delta_energy_percent=1e-3)
    assert "energy_offset_ev" not in reduction_input_record(**base)  # old files still match
    assert reduction_input_record(**base, energy_offset_ev=-12.5)["energy_offset_ev"] == -12.5


def test_task_builder_energy_offset_round_trip(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    window.raw_folder_edit.setText(str(tmp_path / "s"))
    window.energy_offset_spin.setValue(7.5)
    task = window.builder_task()
    assert task.energy_offset_ev == 7.5
    window.energy_offset_spin.setValue(0.0)
    window.populate_builder_from_task(task)
    assert window.energy_offset_spin.value() == 7.5
    assert queue.task_from_json(queue.task_to_json(task)).energy_offset_ev == 7.5
    window.close()
