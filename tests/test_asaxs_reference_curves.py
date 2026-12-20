"""ASAXS: Solvent - Empty, Empty and Air are saved with the sample's GC calibration."""

from pathlib import Path

import h5py
import numpy as np

from aswaxs_live.reduction.stitching import StitchedAsaxsSettings, write_stitched_asaxs_outputs
from aswaxs_live.tools.iq_viewer.viewer import discover_iq_curves


Q = np.linspace(0.01, 0.3, 40)
AIR, EMPTY, GC, SOLVENT, SAMPLE = 1, 2, 3, 4, 5
ENERGIES = (11.80, 11.90)


def _curve(group: int, energy_index: int) -> np.ndarray:
    base = {AIR: 1.0, EMPTY: 3.0, GC: 40.0, SOLVENT: 8.0, SAMPLE: 20.0}[group]
    return base * (1.0 + 0.1 * energy_index) * np.exp(-Q / 0.2) + 0.5


def _combined(tmp_path: Path) -> Path:
    path = tmp_path / "task_analysis.h5"
    with h5py.File(path, "w") as handle:
        curves = handle.create_group("entry/stitched_averages/curves")
        row = 0
        for energy_index, energy in enumerate(ENERGIES, start=1):
            for group in (AIR, EMPTY, GC, SOLVENT, SAMPLE):
                row += 1
                curve = curves.create_group(f"curve_{row:04d}")
                curve.attrs["row_index"] = row
                curve.attrs["energy_index"] = energy_index
                curve.attrs["group_index"] = group
                curve.attrs["energy_kev"] = energy
                curve.create_dataset("q", data=Q)
                curve.create_dataset("I", data=_curve(group, energy_index))
                curve.create_dataset("sigma_I", data=0.01 * _curve(group, energy_index) + 0.001 * group)
    return path


def _settings(pairs: tuple[str, ...], empty_group: int | None = EMPTY) -> StitchedAsaxsSettings:
    return StitchedAsaxsSettings(
        num_groups=5,
        sample_group=None,
        air_group=AIR,
        empty_group=empty_group,
        water_group=None,
        gc_group=GC,
        gc_reference_file=None,
        gc_q_range=(0.03, 0.2),
        capillary_thickness=0.15,
        gc_thickness=0.1055,
        subtract_fluorescence=False,
        fluorescence_level=None,
        fluorescence_reference="latest",
        fluorescence_q_range=(0.8, 1.0),
        asaxs_pairs=pairs,
    )


def _header(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") and "=" in line and not line.startswith("#metadata_json"):
            key, value = line[1:].split("=", 1)
            values[key] = value
    return values


def test_solvent_empty_and_air_are_saved_with_the_sample_calibration(tmp_path: Path) -> None:
    path = _combined(tmp_path)
    assert write_stitched_asaxs_outputs(path, _settings((f"Au:{SAMPLE}:{SOLVENT}",)))

    with h5py.File(path, "r") as handle:
        sample = handle["/entry/asaxs_outputs/Au/corrected_I_q_E"]
        metadata = handle["/entry/asaxs_outputs/Au/metadata"]
        cf = sample["xanos_calibration_factor"][()]
        assert np.isfinite(cf).all() and np.allclose(metadata["xanos_calibration_factor"][()], cf)
        assert np.allclose(metadata["energy"][()], sample["energy"][()])
        references = handle["/entry/asaxs_outputs/Au/references"]
        assert sorted(references) == ["air", "empty", "solvent"]
        for name in ("solvent", "empty", "air"):
            data = references[name]
            assert np.allclose(data["xanos_calibration_factor"][()], sample["xanos_calibration_factor"][()])
            assert np.allclose(data["sample_thickness"][()], 0.15)
            assert np.allclose(data["energy"][()], sample["energy"][()])
            assert np.allclose(data["q"][()], sample["q"][()])
        for row, energy_index in enumerate((1, 2)):
            solvent = _curve(SOLVENT, energy_index) - _curve(EMPTY, energy_index)
            assert np.allclose(references["solvent/I"][row], solvent)
            assert np.allclose(references["empty/I"][row], _curve(EMPTY, energy_index))
            assert np.allclose(references["air/I"][row], _curve(AIR, energy_index))
            # The sample file holds Sample - Solvent = (Sample - Empty) - saved solvent curve.
            sample_minus_empty = _curve(SAMPLE, energy_index) - _curve(EMPTY, energy_index)
            assert np.allclose(sample["I"][row], sample_minus_empty - references["solvent/I"][row])
        assert references["solvent"].attrs["group_index"] == SOLVENT
        assert references["solvent"].attrs["empty_group"] == EMPTY
        records = discover_iq_curves(handle)
    assert any(record.i_path == "/entry/asaxs_outputs/Au/references/solvent/I" for record in records)

    folder = tmp_path / "ASWAXS format" / "Au"
    sample_header = _header(folder / "energy_002_Au_final.dat")
    for name in ("solvent", "empty", "air"):
        files = sorted(path.name for path in (folder / name).glob("*.dat"))
        assert files == [f"energy_001_Au_{name}.dat", f"energy_002_Au_{name}.dat"]
        header = _header(folder / name / f"energy_002_Au_{name}.dat")
        for key in ("Energy", "CF", "Thickness"):
            assert header[key] == sample_header[key]
        assert header["xrf_bkg"] == "0"
        listed = (folder / name / "aswaxs_file_list.txt").read_text(encoding="utf-8").splitlines()
        assert [Path(item).name for item in listed] == files
    # The sample's own file list still names only the sample curves.
    listed = (folder / "aswaxs_file_list.txt").read_text(encoding="utf-8").splitlines()
    assert [Path(item).name for item in listed] == ["energy_001_Au_final.dat", "energy_002_Au_final.dat"]
    data = np.loadtxt(folder / "solvent" / "energy_001_Au_solvent.dat")
    assert np.allclose(data[:, 1], _curve(SOLVENT, 1) - _curve(EMPTY, 1))


def test_no_solvent_curve_when_the_solvent_is_the_empty_group(tmp_path: Path) -> None:
    path = _combined(tmp_path)
    assert write_stitched_asaxs_outputs(path, _settings((f"film:{SAMPLE}:{EMPTY}",)))
    with h5py.File(path, "r") as handle:
        assert sorted(handle["/entry/asaxs_outputs/film/references"]) == ["air", "empty"]
    folder = tmp_path / "ASWAXS format" / "film"
    assert not (folder / "solvent").exists()
    assert (folder / "empty" / "energy_001_film_empty.dat").is_file()


def test_no_solvent_curve_when_the_solvent_is_the_air_group(tmp_path: Path) -> None:
    # A solid sample measured against air: there is no solvent; Air - Empty is not one.
    path = _combined(tmp_path)
    assert write_stitched_asaxs_outputs(path, _settings((f"foil:{SAMPLE}:{AIR}",)))
    with h5py.File(path, "r") as handle:
        assert sorted(handle["/entry/asaxs_outputs/foil/references"]) == ["air", "empty"]
        sample = handle["/entry/asaxs_outputs/foil/corrected_I_q_E/I"][0]
    assert np.allclose(sample, _curve(SAMPLE, 1) - _curve(AIR, 1))
    assert not (tmp_path / "ASWAXS format" / "foil" / "solvent").exists()


def test_without_an_empty_group_the_solvent_curve_is_the_solvent_alone(tmp_path: Path) -> None:
    path = _combined(tmp_path)
    assert write_stitched_asaxs_outputs(path, _settings((f"Au:{SAMPLE}:{SOLVENT}",), empty_group=None))
    with h5py.File(path, "r") as handle:
        references = handle["/entry/asaxs_outputs/Au/references"]
        assert sorted(references) == ["air", "solvent"]
        assert references["solvent"].attrs["curve"] == "solvent"
        assert "empty_group" not in references["solvent"].attrs
        assert np.allclose(references["solvent/I"][0], _curve(SOLVENT, 1))


def test_each_pair_gets_its_own_references(tmp_path: Path) -> None:
    path = _combined(tmp_path)
    pairs = (f"Au:{SAMPLE}:{SOLVENT}", f"Au_offset:{SAMPLE}:{SOLVENT}:5")
    assert write_stitched_asaxs_outputs(path, _settings(pairs))
    with h5py.File(path, "r") as handle:
        first = handle["/entry/asaxs_outputs/Au"]
        second = handle["/entry/asaxs_outputs/Au_offset"]
        # Same groups, but the second pair is evaluated 5 eV higher: its references move with it.
        assert np.allclose(second["references/solvent/energy"][()], first["references/solvent/energy"][()] + 0.005)
        assert np.allclose(second["references/solvent/q"][0], first["references/solvent/q"][0] * (ENERGIES[0] + 0.005) / ENERGIES[0])
        assert np.allclose(second["references/solvent/I"][0], first["references/solvent/I"][0])
        assert np.allclose(
            second["references/solvent/xanos_calibration_factor"][()],
            second["corrected_I_q_E/xanos_calibration_factor"][()],
        )
    assert (tmp_path / "ASWAXS format" / "Au_offset" / "air" / "energy_001_Au_offset_air.dat").is_file()
