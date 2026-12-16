"""Warnings for a calibration that does not belong to the data (detector position, stitch factors).

Modelled on Er_ASWAXS_1 (2026-06): the WAXS PONI was calibrated at WD_Z=1000 but the
data were taken at WD_Z=600; the samples' stitch factors became 4-18x the solvent's.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from aswaxs_live.reduction import solvent_scale as ss
from aswaxs_live.reduction.geometry_checks import (
    CALIBRATION_HINT,
    calibration_position_problem,
    stitch_ratio_problem,
    stitch_ratio_problems,
)
from aswaxs_live.reduction.stitching import stitch_factor_table
from aswaxs_live.workflows.queue import calibration_position_warnings, stitch_warnings
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec

DATA_WAXS = {"WD_X": -75.0, "WD_Y": 23.0, "WD_Z": 600.0, "WD_RY": -5.4925, "SD_X": 30.0, "SD_Y": 45.0}
TEST_WAXS = {"WD_X": -68.0, "WD_Y": 23.0, "WD_Z": 1000.0, "WD_RY": -3.29875, "SD_X": 30.0, "SD_Y": 45.0}


def _frame(path: Path, positions: dict[str, float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("entry/data/data", data=np.ones((1, 4, 4), dtype=np.uint32))
        nd = handle.create_group("entry/instrument/NDAttributes")
        for name, value in positions.items():
            nd.create_dataset(name, data=np.array([value]))
    return path


def _calibration(folder: Path, positions: dict[str, float]) -> Path:
    """A PONI with its calibrant frames in <folder>/<detector>/, as saved at the beamline."""
    for detector in ("Pil300K", "Eig1M"):
        for number in (1, 2):
            _frame(folder / detector / f"AgBH_S_0009_{number:04d}.h5", positions)
    poni = folder / "waxs.poni"
    poni.write_text("poni_version: 2.1\nDistance: 1.0\n", encoding="utf-8")
    return poni


def test_poni_calibrated_at_another_detector_position_is_reported(tmp_path: Path) -> None:
    data = _frame(tmp_path / "raw" / "Eig1M" / "Er_S_0023_0001.h5", DATA_WAXS)
    wrong = _calibration(tmp_path / "test" / "AgBH", TEST_WAXS)
    right = _calibration(tmp_path / "NIST" / "AgBH", DATA_WAXS)

    problem = calibration_position_problem("Eig1M", wrong, data)
    assert problem is not None
    assert "WD_Z=1000" in problem and "WD_Z=600" in problem and "WD_X=-68" in problem
    assert "WD_Y" not in problem  # only the positions that differ are named
    assert CALIBRATION_HINT in problem and "check the PONI or mask file" in problem
    assert calibration_position_problem("Eig1M", right, data) is None
    # The SAXS detector did not move between the two calibrations.
    assert calibration_position_problem("Pil300K", wrong, data) is None


def test_position_check_stays_quiet_when_it_cannot_tell(tmp_path: Path) -> None:
    data = _frame(tmp_path / "raw" / "Er_0001.h5", DATA_WAXS)
    lonely = tmp_path / "alone" / "waxs.poni"
    lonely.parent.mkdir()
    lonely.write_text("Distance: 1.0\n", encoding="utf-8")
    assert calibration_position_problem("Eig1M", lonely, data) is None  # no calibrant frames
    poni = _calibration(tmp_path / "cal", TEST_WAXS)
    assert calibration_position_problem("Eig1M", poni, _frame(tmp_path / "raw" / "bare.h5", {})) is None
    assert calibration_position_problem("SomeDetector", poni, data) is None
    assert calibration_position_problem("Eig1M", poni, None) is None
    assert calibration_position_problem("Eig1M", "", data) is None


def test_one_matching_calibrant_frame_is_enough(tmp_path: Path) -> None:
    folder = tmp_path / "cal"
    poni = _calibration(folder, TEST_WAXS)
    _frame(folder / "Eig1M" / "AgBH_S_0010_0001.h5", DATA_WAXS)  # a later scan at the data's position
    data = _frame(tmp_path / "raw" / "Er_0001.h5", DATA_WAXS)
    assert calibration_position_problem("Eig1M", poni, data) is None


def test_stitch_ratio_warning_uses_the_median_over_energies() -> None:
    factors = {}
    for energy in range(1, 21):
        factors[(energy, 4)] = 0.0083  # solvent
        factors[(energy, 6)] = 0.149  # wrong PONI: 18x
        factors[(energy, 9)] = 0.0129 if energy != 5 else 60.0  # right PONI, one glitched energy
        factors[(energy, 3)] = 0.0021  # 0.25x
    problems = stitch_ratio_problems(factors, [("10pEr", 6, 4), ("2pEr", 9, 4), ("low", 3, 4), ("missing", 7, 4)])
    assert len(problems) == 2
    assert problems[0].startswith("10pEr: its WAXS curve needed a stitch factor 18x the solvent's (median of 20 energies)")
    assert "check the PONI or mask file" in problems[0]
    assert problems[1].startswith("low:") and "0.253x" in problems[1]
    assert stitch_ratio_problem("x", 1.9) is None and stitch_ratio_problem("x", 0.55) is None
    assert stitch_ratio_problem("x", float("nan")) is None and stitch_ratio_problem("x", 0.0) is None
    assert "one energy" in stitch_ratio_problem("x", 3.0)


def _stitched_file(path: Path, factors: dict[tuple[int, int], float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        curves = handle.create_group("entry/stitched_averages/curves")
        for number, ((energy, group), factor) in enumerate(sorted(factors.items()), start=1):
            curve = curves.create_group(f"t_curve_{number:03d}")
            curve.create_dataset("q", data=np.linspace(0.01, 0.5, 5))
            curve.create_dataset("I", data=np.ones(5))
            curve.attrs["energy_index"] = energy
            curve.attrs["group_index"] = group
            curve.attrs["high_q_scale_factor"] = factor
        curves.create_group("broken_curve")  # no attributes: skipped
    return path


def _task(tmp_path: Path, eig1m_poni: str) -> TaskSpec:
    return TaskSpec(
        task_name="Er", raw_folder=str(tmp_path / "raw"), output_dir=str(tmp_path / "out"),
        num_energies=2, num_groups=6, num_frames=1, pil300k_poni="", pil300k_mask="",
        eig1m_poni=eig1m_poni, eig1m_mask="", reduction_mode="asaxs", detector_mode="both",
        asaxs_pairs=[AsaxsPair("10pEr", 6, 4), AsaxsPair("5pEr", 5, 4)],
    )


def test_queue_warns_about_position_and_stitch_factors(tmp_path: Path) -> None:
    _frame(tmp_path / "raw" / "Eig1M" / "Er_S_0023_0001.h5", DATA_WAXS)
    task = _task(tmp_path, str(_calibration(tmp_path / "test" / "AgBH", TEST_WAXS)))
    warnings = calibration_position_warnings(task)
    assert len(warnings) == 1 and warnings[0].startswith("Eig1M: waxs.poni was calibrated")

    factors = {(e, g): f for e in (1, 2) for g, f in ((4, 0.35), (5, 0.36), (6, 4.2))}
    _stitched_file(task.combined_h5_path(), factors)
    assert stitch_factor_table(task.combined_h5_path())[(1, 6)] == pytest.approx(4.2)
    stitched = stitch_warnings(task)
    assert len(stitched) == 1 and stitched[0].startswith("stitching: 10pEr: its WAXS curve needed a stitch factor 12x")

    fixed = _task(tmp_path, str(_calibration(tmp_path / "NIST" / "AgBH", DATA_WAXS)))
    assert calibration_position_warnings(fixed) == []
    assert stitch_warnings(TaskSpec(**{**fixed.__dict__, "detector_mode": "eig1m"})) == []


def test_online_raw_file_test_warns_about_the_detector_position(tmp_path: Path) -> None:
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    from aswaxs_live.tools.online_reducer.config import DetectorSetup
    from aswaxs_live.tools.online_reducer.setup_checks import check_raw_file

    folder = tmp_path / "test" / "AgBH"
    _calibration(folder, TEST_WAXS)
    poni = folder / "waxs_eiger.poni"
    AzimuthalIntegrator(dist=1.0, poni1=0.05, poni2=0.05, detector="Eiger2_1M", wavelength=1e-10).save(str(poni))
    mask = tmp_path / "m.npy"
    np.save(mask, np.zeros((1062, 1028), dtype=np.uint8))
    raw = tmp_path / "raw" / "Eig1M" / "Er_S_0023_0001.h5"
    raw.parent.mkdir(parents=True)
    with h5py.File(raw, "w") as handle:
        handle.create_dataset("entry/data/data", data=np.ones((1, 1062, 1028), dtype=np.uint16))
        nd = handle.create_group("entry/instrument/NDAttributes")
        for name, value in {**DATA_WAXS, "SPDS": 3500.0}.items():
            nd.create_dataset(name, data=np.array([value]))
    result = check_raw_file(DetectorSetup("Eig1M", "tcp://h:1", "Eig1M", str(poni), str(mask), "SPDS"), str(raw), "entry/data/data")
    assert result.errors == []
    assert any("WD_Z=1000" in text and "check the PONI or mask file" in text for text in result.warnings)


def test_scale_estimate_panel_shows_both_warnings(tmp_path: Path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    panel = window.solvent_scale_panel
    window._set_pair_rows([("10pEr", "6", "4", "")])
    window._solvent_scale_pair()
    estimate = ss.SolventScaleEstimate(
        alpha=12.5, sigma=0.03, space="stitched SAXS+WAXS", energy_index=1, energy_kev=8.358, frames_per_group=10,
        stitch_ratio=18.0, calibration_warnings=["Eig1M: waxs.poni was calibrated with the detector at WD_Z=1000 ..."],
    )
    panel.show_estimate(estimate)
    text = panel.result_label.text()
    assert "WD_Z=1000" in text and "18x the solvent's" in text and "check the PONI or mask file" in text
    assert "differs from 1 by more than 5%" not in text  # the specific warning replaces the generic one

    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda _parent, title, text, *a: shown.append((title, text)))
    _frame(tmp_path / "raw" / "Eig1M" / "Er_S_0023_0001.h5", DATA_WAXS)
    window._warn_calibration_position(_task(tmp_path, str(_calibration(tmp_path / "test" / "AgBH", TEST_WAXS))))
    assert shown and shown[0][0] == "Calibration may not match the data" and "WD_Z=600" in shown[0][1]
    shown.clear()
    window._warn_calibration_position(_task(tmp_path, str(_calibration(tmp_path / "NIST" / "AgBH", DATA_WAXS))))
    assert shown == []
    window.close()
