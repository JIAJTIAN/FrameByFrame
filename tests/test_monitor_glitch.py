"""Monitor glitches: frame rejection in the group average, outlier energies in the alpha fit (6.16.0)."""

from pathlib import Path

import numpy as np

from aswaxs_live.reduction.aswaxs_sequence import (
    MONITOR_OUTLIER_REASON,
    FrameCurve,
    ManifestItem,
    average_groups,
    monitor_within_band,
)
from aswaxs_live.reduction.solvent_scale import ScaleCurve, fit_solvent_scale, outlier_energies


def _frame(tmp_path: Path, index: int, monitor: float, counts: np.ndarray, q: np.ndarray) -> FrameCurve:
    return FrameCurve(
        item=ManifestItem(index, 5, 8, index, tmp_path / f"raw_{index}.h5"),
        energy_kev=8.0,
        monitor_value=monitor,
        q=q,
        intensity=counts,
        intensity_error=np.sqrt(counts),
        total_intensity=float(np.sum(counts)),
        normalized_intensity=counts / monitor,
        normalized_error=np.sqrt(counts) / monitor,
    )


def test_monitor_band_flags_glitches_only() -> None:
    monitors = [3499.0, 3510.0, 1.0, 3475.0, 3527.0, np.nan, 0.0, 8000.0]
    assert monitor_within_band(monitors).tolist() == [True, True, False, True, True, False, False, False]
    assert monitor_within_band([0.0, np.nan]).tolist() == [False, False]


def test_group_average_drops_a_frame_whose_monitor_read_one(tmp_path: Path) -> None:
    # Er_ASWAXS_1 S_0023_0944: SPDS = 1 while the image is normal; the raw totals look fine.
    q = np.linspace(0.01, 0.3, 50)
    counts = 1000.0 * np.exp(-5.0 * q)
    rng = np.random.default_rng(1)
    monitors = 3500.0 + rng.normal(0.0, 15.0, 20)
    monitors[3] = 1.0
    curves = [_frame(tmp_path, index + 1, monitor, counts * (1 + 0.001 * index), q) for index, monitor in enumerate(monitors)]

    average = average_groups(curves, zmax=3.5)[0]

    assert average.kept_count == 19
    assert average.dropped_sequence_indices == [4]
    assert average.rejection_reasons == {4: MONITOR_OUTLIER_REASON}
    assert average.frame_monitor_ok.tolist().count(False) == 1
    np.testing.assert_allclose(average.avg_intensity, counts / 3500.0, rtol=0.02)


def test_monitor_glitch_also_dropped_when_frames_are_chosen_by_hand(tmp_path: Path) -> None:
    q = np.linspace(0.01, 0.3, 50)
    counts = 1000.0 * np.exp(-5.0 * q)
    curves = [_frame(tmp_path, index + 1, monitor, counts, q) for index, monitor in enumerate([3500.0, 3500.0, 1.0, 3500.0])]

    average = average_groups(curves, 3.5, keep_override={(5, 8): np.ones(4, dtype=bool)})[0]

    assert average.kept_count == 3
    assert average.rejection_reasons == {3: MONITOR_OUTLIER_REASON}


def _scale_curves(alpha: float, broken: dict[int, float] | None = None) -> list[ScaleCurve]:
    q = np.linspace(0.2, 0.6, 120)
    curves = []
    for energy in range(1, 11):
        solvent = 1.0 + 0.3 * np.exp(-((q - 0.45) / 0.15) ** 2) + 0.01 * energy
        sample = alpha * solvent + 2e-4 * energy * q**-4
        sample = sample * (broken or {}).get(energy, 1.0)
        sigma = 0.002 * np.ones_like(q)
        curves.append(ScaleCurve(energy, q, sample, sigma, solvent, sigma))
    return curves


def test_alpha_fit_leaves_out_an_energy_with_a_broken_curve() -> None:
    clean = fit_solvent_scale(_scale_curves(1.1))
    broken = fit_solvent_scale(_scale_curves(1.1, {5: 176.0}))
    kept_in = fit_solvent_scale(_scale_curves(1.1, {5: 176.0}), exclude_outliers=False)

    assert clean.energies_excluded == []
    assert abs(clean.alpha - 1.1) < 1e-3
    assert broken.energies_excluded == [5]
    assert 5 not in broken.energies_used and len(broken.energies_used) == 9
    assert abs(broken.alpha - 1.1) < 1e-3
    assert broken.per_energy[5][0] > 100  # still reported, so the energy can be checked
    assert abs(kept_in.alpha - 1.1) > 0.1
    assert broken.as_metadata()["solvent_scale_energies_excluded"] == [5]


def test_outlier_energies_needs_a_consensus() -> None:
    assert outlier_energies({1: (1.0, 0.01), 2: (50.0, 0.01)}) == []  # two energies: no majority
    assert outlier_energies({1: (1.0, 0.0), 2: (1.02, 0.0), 3: (0.98, 0.0), 4: (1.1, 0.0)}) == []  # 10% off: kept
    assert outlier_energies({1: (1.0, 0.0), 2: (1.0, 0.0), 3: (3.0, 0.0), 4: (3.0, 0.0)}) == []  # half off: no consensus
    assert outlier_energies({1: (1.0, 0.0), 2: (1.01, 0.0), 3: (0.99, 0.0), 4: (2.0, 0.0)}) == [4]


def test_blank_pair_names_default_to_sample_and_group() -> None:
    import argparse

    from aswaxs_live.reduction.aswaxs_sequence import extraction_recipes

    args = argparse.Namespace(
        asaxs_extraction_plan=None, air_group=2, empty_group=3, gc_group=1, water_group=None,
        sample_group=None, asaxs_output_name="sample", asaxs_pair=["10pEr:6:4", ":7:4", " :8:4"],
    )
    assert [recipe.output_name for recipe in extraction_recipes(args)] == ["10pEr", "sample_7", "sample_8"]


def test_single_sample_group_defaults_to_sample_and_group() -> None:
    import argparse

    from aswaxs_live.reduction.aswaxs_sequence import build_parser, extraction_recipes

    base = dict(asaxs_extraction_plan=None, air_group=2, empty_group=3, gc_group=1, water_group=4, sample_group=6, asaxs_pair=[])
    assert [r.output_name for r in extraction_recipes(argparse.Namespace(**base, asaxs_output_name=None))] == ["sample_6"]
    assert [r.output_name for r in extraction_recipes(argparse.Namespace(**base, asaxs_output_name="  "))] == ["sample_6"]
    assert [r.output_name for r in extraction_recipes(argparse.Namespace(**base, asaxs_output_name="10pEr"))] == ["10pEr"]
    assert build_parser().get_default("asaxs_output_name") is None
