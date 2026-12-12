from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction.aswaxs_sequence import (
    FinalOutput,
    _write_legacy_final_group,
    _write_named_asaxs_outputs,
)
from aswaxs_live.reduction.xanos_export import export_analysis_h5_to_xanos_format
from aswaxs_live.tools.iq_viewer.viewer import discover_iq_curves


Q = np.linspace(0.01, 0.2, 6)


def _output(name: str, energy_index: int, scale: float, cf: float) -> FinalOutput:
    return FinalOutput(
        path=Path("unused.dat"),
        component_path=Path("unused_components.dat"),
        output_name=name,
        energy_index=energy_index,
        energy_kev=9.6 + 0.01 * energy_index,
        q=Q,
        I=scale * np.arange(1.0, 7.0),
        sigma_I=0.1 * np.ones(6),
        component_names=[],
        component_columns=[],
        metadata={
            "sample_group": 4,
            "water_group": 5,
            "empty_group": 3,
            "air_group": 2,
            "gc_group": None,
            "sample_thickness": 0.15,
            "gc_standard_thickness": 0.1055,
            "xanos_calibration_factor": cf,
            "absolute_scale_factor": cf / 0.15,
            "fluorescence_background": 0.0,
            "xanos_scale_formula": "I_absolute = I_exported * CF / sample_thickness",
        },
    )


def _write(tmp_path: Path) -> Path:
    path = tmp_path / "task_analysis.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("entry")
    outputs = [
        _output("P5W30 Zn60mM", 2, 2.0, 1.2),
        _output("P5W30 Zn60mM", 1, 1.0, 1.1),
        _output("Blank", 1, 5.0, 1.0),
    ]
    _write_named_asaxs_outputs(path, outputs)
    _write_legacy_final_group(path, outputs)
    return path


def test_named_output_metadata_holds_typed_per_sample_scalars(tmp_path: Path) -> None:
    path = _write(tmp_path)
    with h5py.File(path, "r") as handle:
        metadata = handle["/entry/asaxs_outputs/P5W30_Zn60mM/metadata"]
        assert metadata["sample_group"][()] == 4
        assert metadata["solvent_group"][()] == 5
        assert metadata["sample_thickness"][()] == 0.15
        assert metadata["gc_group"][()].decode() == "unknown"
        assert metadata["output_name"][()].decode() == "P5W30 Zn60mM"
        for per_energy in ("fluorescence_background", "water_group"):
            assert per_energy not in metadata
        # 6.8.0: the per-energy CF is also kept in metadata, one value per row of corrected_I_q_E.
        assert np.allclose(metadata["xanos_calibration_factor"][()], [1.1, 1.2])
        assert np.allclose(metadata["absolute_scale_factor"][()], [1.1 / 0.15, 1.2 / 0.15])

        data = handle["/entry/asaxs_outputs/P5W30_Zn60mM/corrected_I_q_E"]
        assert np.allclose(data["xanos_calibration_factor"][()], [1.1, 1.2])
        assert np.allclose(data["absolute_scale_factor"][()], [1.1 / 0.15, 1.2 / 0.15])


def test_final_is_a_soft_link_to_the_first_named_output(tmp_path: Path) -> None:
    path = _write(tmp_path)
    with h5py.File(path, "r") as handle:
        link = handle["/entry/final"].get("corrected_I_q_E", getlink=True)
        assert isinstance(link, h5py.SoftLink)
        assert link.path == "/entry/asaxs_outputs/P5W30_Zn60mM/corrected_I_q_E"
        final_i = handle["/entry/final/corrected_I_q_E/I"][()]
        assert np.allclose(final_i, handle["/entry/asaxs_outputs/P5W30_Zn60mM/corrected_I_q_E/I"][()])
        assert isinstance(handle["/entry"].get("final"), h5py.Group)


def test_viewer_lists_linked_final_curves_only_once(tmp_path: Path) -> None:
    path = _write(tmp_path)
    with h5py.File(path, "r") as handle:
        records = discover_iq_curves(handle)
    i_paths = [record.i_path for record in records]
    assert not any(p.startswith("/entry/final/") for p in i_paths)
    assert i_paths.count("/entry/asaxs_outputs/P5W30_Zn60mM/corrected_I_q_E/I") == 2


def test_xanos_export_reads_per_energy_cf_and_thickness(tmp_path: Path) -> None:
    path = _write(tmp_path)
    written = export_analysis_h5_to_xanos_format(path)
    dat_files = sorted(p for p in written if p.suffix == ".dat" and p.parent.name == "P5W30_Zn60mM")
    assert [p.name for p in dat_files] == ["energy_001_P5W30_Zn60mM_final.dat", "energy_002_P5W30_Zn60mM_final.dat"]
    header = dat_files[1].read_text(encoding="utf-8").splitlines()
    assert "#CF=1.2" in header
    assert "#Thickness=0.15" in header
