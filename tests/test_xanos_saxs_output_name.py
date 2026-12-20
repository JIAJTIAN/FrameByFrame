from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction.xanos_export import export_analysis_h5_to_xanos_format


def test_saxs_xanos_export_uses_requested_output_name(tmp_path: Path):
    analysis_h5 = tmp_path / "task_name_analysis.h5"
    with h5py.File(analysis_h5, "w") as handle:
        data = handle.create_group("/entry/process_01_reduction/data")
        data.create_dataset("q", data=np.linspace(0.01, 0.1, 5))
        data.create_dataset("I", data=np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0]]))
        data.create_dataset("sigma_I", data=np.asarray([[0.1, 0.2, 0.3, 0.4, 0.5]]))
        data.create_dataset("energy", data=np.asarray([12.0]))

    written = export_analysis_h5_to_xanos_format(analysis_h5, saxs_output_name="SAXS_sample_A")

    dat_files = [path for path in written if path.suffix == ".dat"]
    assert len(dat_files) == 1
    assert dat_files[0].parent == tmp_path / "ASWAXS format" / "SAXS_sample_A"
    assert dat_files[0].name == "SAXS_sample_A_final.dat"
    assert "output_name\": \"SAXS_sample_A" in dat_files[0].read_text(encoding="utf-8")


def test_force_saxs_ignores_stale_final_branch(tmp_path: Path):
    analysis_h5 = tmp_path / "task_name_analysis.h5"
    q = np.linspace(0.01, 0.1, 5)
    with h5py.File(analysis_h5, "w") as handle:
        saxs = handle.create_group("/entry/process_01_reduction/data")
        saxs.create_dataset("q", data=q)
        saxs.create_dataset("I", data=np.asarray([[10.0, 20.0, 30.0, 40.0, 50.0]]))
        saxs.create_dataset("sigma_I", data=np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0]]))
        saxs.create_dataset("energy", data=np.asarray([12.0]))

        stale = handle.create_group("/entry/final/corrected_I_q_E")
        stale.create_dataset("q", data=q)
        stale.create_dataset("I", data=np.asarray([[1.0, 1.0, 1.0, 1.0, 1.0]]))
        stale.create_dataset("sigma_I", data=np.asarray([[0.1, 0.1, 0.1, 0.1, 0.1]]))
        stale.create_dataset("energy", data=np.asarray([9.0]))

    written = export_analysis_h5_to_xanos_format(analysis_h5, saxs_output_name="SAXS_real_name", force_saxs=True)

    dat_files = [path for path in written if path.suffix == ".dat"]
    assert len(dat_files) == 1
    assert dat_files[0].parent == tmp_path / "ASWAXS format" / "SAXS_real_name"
    assert dat_files[0].name == "SAXS_real_name_final.dat"
    data = np.loadtxt(dat_files[0])
    assert np.allclose(data[:, 1], [10.0, 20.0, 30.0, 40.0, 50.0])


def test_asaxs_xanos_export_keeps_energy_prefix(tmp_path: Path):
    analysis_h5 = tmp_path / "asaxs_task_analysis.h5"
    q = np.linspace(0.01, 0.1, 5)
    with h5py.File(analysis_h5, "w") as handle:
        data = handle.create_group("/entry/asaxs_outputs/Sample_A/corrected_I_q_E")
        data.create_dataset("q", data=q)
        data.create_dataset("I", data=np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0]]))
        data.create_dataset("sigma_I", data=np.asarray([[0.1, 0.2, 0.3, 0.4, 0.5]]))
        data.create_dataset("energy", data=np.asarray([12.0]))

    written = export_analysis_h5_to_xanos_format(analysis_h5)

    dat_files = [path for path in written if path.suffix == ".dat"]
    assert len(dat_files) == 1
    assert dat_files[0].parent == tmp_path / "ASWAXS format" / "Sample_A"
    assert dat_files[0].name == "energy_001_Sample_A_final.dat"


def _stitched_saxs_h5(path: Path, groups: list[int]) -> None:
    q = np.linspace(0.01, 0.1, 5)
    with h5py.File(path, "w") as handle:
        curves = handle.create_group("/entry/stitched_averages/curves")
        for row, group_index in enumerate(groups, start=1):
            curve = curves.create_group(f"demo_curve_{row:03d}")
            curve.create_dataset("q", data=q)
            curve.create_dataset("I", data=np.full(5, float(group_index)))
            curve.create_dataset("sigma_I", data=np.full(5, 0.1))
            curve.attrs["group_index"] = group_index
            curve.attrs["energy_kev"] = 12.0


def test_saxs_group_names_go_into_file_names_and_headers(tmp_path: Path):
    analysis_h5 = tmp_path / "demo_analysis.h5"
    _stitched_saxs_h5(analysis_h5, [1, 2, 3, 4])

    written = export_analysis_h5_to_xanos_format(
        analysis_h5,
        saxs_output_name="AuNP_series",
        force_saxs=True,
        saxs_group_names={2: "water", 3: "AuNP 10nm", 4: "AuNP 10nm"},
    )

    names = sorted(path.name for path in written if path.suffix == ".dat")
    assert names == [
        "AuNP_series_001_final.dat",  # unnamed: as before
        "AuNP_series_002_water_final.dat",
        "AuNP_series_003_AuNP_10nm_final.dat",
        "AuNP_series_004_AuNP_10nm_final.dat",  # same sample twice: two files
    ]
    text = (tmp_path / "ASWAXS format" / "AuNP_series" / "AuNP_series_002_water_final.dat").read_text(encoding="utf-8")
    assert '"group_name": "water"' in text and '"group_index": 2' in text
    data = np.loadtxt(tmp_path / "ASWAXS format" / "AuNP_series" / "AuNP_series_003_AuNP_10nm_final.dat")
    assert np.allclose(data[:, 1], 3.0)


def test_saxs_group_names_follow_the_group_not_the_row(tmp_path: Path):
    analysis_h5 = tmp_path / "demo_analysis.h5"
    _stitched_saxs_h5(analysis_h5, [1, 3])  # group 2 missing from the stitched set

    written = export_analysis_h5_to_xanos_format(
        analysis_h5, saxs_output_name="S", force_saxs=True, saxs_group_names={2: "two", 3: "three"}
    )

    assert sorted(path.name for path in written if path.suffix == ".dat") == ["S_001_final.dat", "S_002_three_final.dat"]


def test_single_detector_saxs_rows_use_the_recorded_group_index(tmp_path: Path):
    analysis_h5 = tmp_path / "demo_analysis.h5"
    with h5py.File(analysis_h5, "w") as handle:
        data = handle.create_group("/entry/process_01_reduction/data")
        data.create_dataset("q", data=np.linspace(0.01, 0.1, 5))
        data.create_dataset("I", data=np.ones((2, 5)))
        data.create_dataset("sigma_I", data=np.full((2, 5), 0.1))
        data.create_dataset("energy", data=np.asarray([12.0, 12.0]))
        data.create_dataset("group_index", data=np.asarray([1, 2]))

    written = export_analysis_h5_to_xanos_format(
        analysis_h5, saxs_output_name="S", force_saxs=True, saxs_group_names={2: "film"}
    )

    assert sorted(path.name for path in written if path.suffix == ".dat") == ["S_001_final.dat", "S_002_film_final.dat"]
