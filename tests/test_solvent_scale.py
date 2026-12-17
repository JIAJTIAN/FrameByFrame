"""Solvent scale: I_net = I_sample - alpha * I_solvent, alpha fitted globally or set by hand."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from aswaxs_live.reduction import aswaxs_sequence as core
from aswaxs_live.reduction import solvent_scale as ss
from aswaxs_live.reduction.solvent_scale import ScaleCurve, fit_solvent_scale
from aswaxs_live.workflows.queue import task_corrections_record, task_from_json, task_to_json
from aswaxs_live.workflows.task import AsaxsPair, TaskSpec


Q = np.geomspace(0.003, 0.6, 600)
RNG = np.random.default_rng(3)


def _solvent(q: np.ndarray, level: float = 1e-3) -> np.ndarray:
    # Flat with a gentle rise, like water below the 2 A^-1 peak.
    return level * (1.0 + 0.4 * q**2)


def _curves(alpha: float, exponent: float, energies: int = 6, noise: float = 2e-3) -> list[ScaleCurve]:
    curves = []
    for energy in range(1, energies + 1):
        solvent = _solvent(Q, 1e-3 * (1 + 0.1 * energy))  # level changes with energy (monitor response)
        particle = 2e-8 * (1 + 0.2 * energy) * Q**-exponent
        sample = alpha * solvent + particle
        s_sigma = noise * sample
        w_sigma = noise * solvent
        curves.append(
            ScaleCurve(
                energy,
                Q,
                sample + RNG.normal(0, s_sigma),
                s_sigma,
                solvent + RNG.normal(0, w_sigma),
                w_sigma,
            )
        )
    return curves


def test_global_fit_recovers_alpha_with_one_value_for_all_energies() -> None:
    fit = fit_solvent_scale(_curves(1.07, 4.0), (0.30, 0.55))
    assert fit is not None
    assert abs(fit.alpha - 1.07) < 3 * fit.sigma + 1e-3
    assert fit.energies_used == [1, 2, 3, 4, 5, 6] and len(fit.per_energy) == 6
    assert fit.exponent == 4.0 and not fit.exponent_fitted


def test_exponent_must_match_the_system_or_be_fitted() -> None:
    chains = _curves(0.98, 2.0, noise=5e-4)  # Gaussian-chain tail, q^-2
    right = fit_solvent_scale(chains, (0.30, 0.55), exponent=2.0)
    wrong = fit_solvent_scale(chains, (0.30, 0.55), exponent=4.0)
    free = fit_solvent_scale(chains, (0.30, 0.55), exponent=0.0)
    assert abs(right.alpha - 0.98) < 2e-3
    assert abs(wrong.alpha - 0.98) > abs(right.alpha - 0.98)  # the Porod term leaves part of q^-2 in alpha
    # In a narrow window n trades off against the solvent's own slope, so n is loosely determined;
    # alpha stays right, and its error includes the spread over the allowed exponents.
    assert free.exponent_fitted and free.exponent_sigma > 0
    assert abs(free.alpha - 0.98) < 3 * free.sigma + 2e-3


def test_uncovered_window_gives_no_fit() -> None:
    saxs_only = [ScaleCurve(c.energy_index, c.q[c.q < 0.2], c.sample[c.q < 0.2], c.sample_sigma[c.q < 0.2],
                            c.solvent[c.q < 0.2], c.solvent_sigma[c.q < 0.2]) for c in _curves(1.0, 4.0)]
    assert fit_solvent_scale(saxs_only, (0.30, 0.55)) is None


# ---- correction step ---------------------------------------------------------

def _average(energy: int, group: int, intensity: np.ndarray, q: np.ndarray = Q) -> core.GroupAverage:
    return core.GroupAverage(
        energy_index=energy, group_index=group, q=q, energy_kev=11.9 - 0.01 * energy,
        avg_intensity=intensity, avg_error=np.abs(intensity) * 2e-3 + 1e-9, frame_count=10, kept_count=10,
        dropped_count=0, kept_sequence_indices=[], dropped_sequence_indices=[], avg_total_intensity=1.0, avg_monitor_value=1.0,
    )


def _averages(alpha: float, q: np.ndarray = Q) -> list[core.GroupAverage]:
    rows = []
    for energy in (1, 2, 3):
        solvent = _solvent(q) + 2e-4  # includes the cell/empty scattering
        rows += [
            _average(energy, 3, np.full_like(q, 2e-4), q),  # empty
            _average(energy, 4, solvent, q),
            _average(energy, 5, alpha * solvent + 3e-8 * q**-4, q),
        ]
    return rows


def _args(**extra) -> argparse.Namespace:
    parser = core.build_parser()
    args = parser.parse_args(["--poni", "x.poni", "--mask", "x.msk", "--asaxs-pair", "Au:5:4", "--empty-group", "3", "--capillary-thickness", "0.15"])
    for key, value in extra.items():
        setattr(args, key, value)
    return args


def _outputs(args, averages):
    return [o for recipe in core.extraction_recipes(args) for o in core.final_outputs_for_recipe(averages, args, Path("."), recipe, write_text=False)]


def test_fit_mode_subtracts_the_fitted_scaled_solvent() -> None:
    averages = _averages(1.07)
    outputs = _outputs(_args(solvent_scale_mode="fit"), averages)
    meta = outputs[0].metadata
    assert meta["solvent_scale_status"] == "global fit"
    assert abs(meta["solvent_scale_factor"] - 1.07) < 1e-3
    window = Q > 0.3
    # What is left is the particle term only: no solvent over- or under-subtraction.
    np.testing.assert_allclose(outputs[0].I[window], 3e-8 * Q[window] ** -4, rtol=0.05)


def test_fixed_one_keeps_the_former_sample_minus_solvent() -> None:
    averages = _averages(1.07)
    outputs = _outputs(_args(), averages)  # CLI default: fixed 1.0
    sample, solvent = averages[2].avg_intensity, averages[1].avg_intensity
    np.testing.assert_array_equal(outputs[0].I, sample - solvent)
    np.testing.assert_allclose(outputs[0].sigma_I, np.hypot(averages[2].avg_error, averages[1].avg_error))
    assert outputs[0].metadata["solvent_scale_status"] == "fixed"


def test_fit_falls_back_to_the_setup_value_without_the_q_window() -> None:
    q = Q[Q < 0.2]
    outputs = _outputs(_args(solvent_scale_mode="fit", solvent_scale=1.05), _averages(1.07, q))
    meta = outputs[0].metadata
    assert meta["solvent_scale_factor"] == 1.05 and "setup value used" in meta["solvent_scale_status"]


def test_thickness_mode_and_fitted_sample_thickness() -> None:
    averages = _averages(1.07)
    ratio = _outputs(_args(solvent_scale_mode="thickness", solvent_thickness=0.12), averages)[0].metadata
    assert ratio["solvent_scale_factor"] == pytest.approx(0.15 / 0.12)
    fitted = _outputs(_args(solvent_scale_mode="fit", solvent_thickness=0.15, solvent_scale_sets_thickness=True), averages)[0].metadata
    assert fitted["sample_thickness"] == pytest.approx(fitted["solvent_scale_factor"] * 0.15)
    assert fitted["solvent_scale_entered_sample_thickness"] == 0.15


# ---- task settings -------------------------------------------------------------

def _task(**extra) -> TaskSpec:
    return TaskSpec("t", "raw", "out", 3, 5, 10, "", "", "", "", asaxs_pairs=[AsaxsPair("Au", 5, 4)], **extra)


def test_old_saved_tasks_keep_the_unscaled_solvent_and_their_records() -> None:
    payload = task_to_json(_task())
    for key in [key for key in payload if key.startswith("solvent_")]:
        del payload[key]
    old = task_from_json(payload)
    assert (old.solvent_scale_mode, old.solvent_scale, old.solvent_thickness) == ("fixed", 1.0, 0.15)
    assert "solvent_scale" not in task_corrections_record(old, "stitching", None)
    new = _task()
    assert new.solvent_scale_mode == "fit"
    assert task_corrections_record(new, "stitching", None)["solvent_scale"]["solvent_scale_mode"] == "fit"


def test_thickness_mode_task_passes_the_ratio() -> None:
    task = _task(solvent_scale_mode="thickness", capillary_thickness=0.16, solvent_thickness=0.15)
    assert task.solvent_scale_settings()["solvent_scale"] == pytest.approx(0.16 / 0.15)


# ---- one-energy estimate (Task Builder) ------------------------------------------

def test_estimate_stitches_waxs_onto_saxs_before_fitting(monkeypatch) -> None:
    """Each group's WAXS is rescaled onto its SAXS; alpha differs from the WAXS-only value by that ratio."""
    q_saxs = np.geomspace(0.003, 0.21, 400)
    q_waxs = np.geomspace(0.11, 0.6, 400)
    alpha_true = 1.0
    stitch = {"sample": 0.010, "solvent": 0.0093}  # WAXS/SAXS monitor ratio differs per group

    def fake_group_curve(_core, detector, paths, *_args):
        role = "sample" if "S" in paths[0] else "solvent"
        q = q_saxs if detector.detector == "Pil300K" else q_waxs
        solvent = _solvent(q)
        values = alpha_true * solvent + 3e-8 * q**-4 if role == "sample" else solvent
        if detector.detector == "Eig1M":
            values = values / stitch[role]
        return q, values, values * 1e-3, 11.9

    monkeypatch.setattr(ss, "_group_curve", fake_group_curve)
    files = [f"{'S' if (index // 10) % 5 == 4 else 'W'}_{index}.h5" for index in range(150)]
    detectors = [ss.DetectorInput("Pil300K", files, "p", "m", "SPD"), ss.DetectorInput("Eig1M", files, "p", "m", "WPD")]
    estimate = ss.estimate_solvent_scale(detectors, num_groups=5, num_frames=10, energy_index=1, sample_group=5, solvent_group=4)
    assert estimate.space == "stitched SAXS+WAXS"
    assert estimate.alpha == pytest.approx(alpha_true, rel=2e-3)
    # On WAXS alone the two groups carry different monitor ratios: alpha' = alpha * s_solvent / s_sample.
    assert estimate.detector_alpha["Eig1M"] == pytest.approx(alpha_true * stitch["solvent"] / stitch["sample"], rel=5e-3)
    assert ss.sequence_files(files, 5, 10, 1, 5) == files[40:50]


def test_builder_panel_round_trip_and_estimate(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    panel = window.solvent_scale_panel
    window.capillary_spin.setValue(0.15)
    panel.set_settings({"solvent_scale_mode": "fit", "solvent_scale_exponent": 2.0, "solvent_thickness": 0.14})
    window._set_pair_rows([("Au", "5", "4", "")])
    assert window._solvent_scale_pair() == ("Au", 5, 4)
    task = window.builder_task()
    assert (task.solvent_scale_mode, task.solvent_scale_exponent, task.solvent_thickness) == ("fit", 2.0, 0.14)

    estimate = ss.SolventScaleEstimate(alpha=1.069, sigma=0.002, space="stitched SAXS+WAXS", energy_index=1,
                                       energy_kev=11.919, frames_per_group=10, detector_alpha={"Eig1M": 0.995})
    panel.show_estimate(estimate)
    assert panel.alpha_spin.value() == pytest.approx(1.069)
    assert "1.069" in panel.result_label.text() and "0.1497" in panel.result_label.text()  # 1.069 x 0.14
    panel.use_thickness_button.click()
    assert window.capillary_spin.value() == pytest.approx(1.069 * 0.14, abs=1e-4)

    panel.set_settings({"solvent_scale_mode": "thickness", "solvent_thickness": 0.15})
    assert panel.alpha_spin.value() == pytest.approx(window.capillary_spin.value() / 0.15, abs=1e-4)
    window.close()


# ---- "No scaling" mode (6.19.1) ---------------------------------------------------

def test_no_scaling_mode_subtracts_the_solvent_as_measured() -> None:
    averages = _averages(1.07)
    outputs = _outputs(_args(solvent_scale_mode="none", solvent_scale=1.3, solvent_thickness=0.12), averages)
    sample, solvent = averages[2].avg_intensity, averages[1].avg_intensity
    np.testing.assert_array_equal(outputs[0].I, sample - solvent)  # no fit, the typed 1.3 is ignored
    meta = outputs[0].metadata
    assert meta["solvent_scale_mode"] == "none" and meta["solvent_scale_factor"] == 1.0
    assert meta["solvent_scale_status"] == "not scaled (alpha = 1)"
    assert "solvent_scale_reduced_chi2" not in meta


def test_no_scaling_task_passes_one_and_records_like_the_former_default() -> None:
    task = _task(solvent_scale_mode="none", solvent_scale=1.3, solvent_scale_sets_thickness=True)
    settings = task.solvent_scale_settings()
    assert settings["solvent_scale"] == 1.0 and settings["solvent_scale_sets_thickness"] is False
    assert "solvent_scale" not in task_corrections_record(task, "stitching", None)
    assert task_from_json(task_to_json(task)).solvent_scale_mode == "none"


def test_builder_panel_no_scaling_locks_alpha_and_keeps_the_typed_value(tmp_path, monkeypatch) -> None:
    from aswaxs_live.app import dashboard
    from aswaxs_live.app.qt import QtWidgets

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = dashboard.DashboardWindow()
    panel = window.solvent_scale_panel
    assert panel.mode_combo.findData("none") >= 0
    panel.set_settings({"solvent_scale_mode": "fixed", "solvent_scale": 1.07})
    panel.mode_combo.setCurrentIndex(panel.mode_combo.findData("none"))
    assert panel.alpha_spin.value() == 1.0 and not panel.alpha_spin.isEnabled()
    assert not panel.exponent_combo.isEnabled() and not panel.q_min_spin.isEnabled()
    assert not panel.sets_thickness_check.isEnabled()
    assert window.builder_task().solvent_scale_mode == "none"
    assert window.builder_task().solvent_scale_settings()["solvent_scale"] == 1.0

    estimate = ss.SolventScaleEstimate(alpha=1.069, sigma=0.002, space="stitched SAXS+WAXS", energy_index=1,
                                       energy_kev=11.919, frames_per_group=10, detector_alpha={})
    panel.show_estimate(estimate)  # an estimate is shown but does not change the locked 1
    assert panel.alpha_spin.value() == 1.0 and "1.069" in panel.result_label.text()

    saved = panel.settings()
    panel.mode_combo.setCurrentIndex(panel.mode_combo.findData("fixed"))
    assert panel.alpha_spin.value() == pytest.approx(1.069) and panel.alpha_spin.isEnabled()

    panel.set_settings(saved)  # reload a "none" task: still locked, the kept value comes back on leaving
    assert panel.mode_combo.currentData() == "none" and panel.alpha_spin.value() == 1.0
    panel.mode_combo.setCurrentIndex(panel.mode_combo.findData("fit"))
    assert panel.alpha_spin.value() == pytest.approx(1.069)
    window.close()
