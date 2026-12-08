from __future__ import annotations

import re
from pathlib import Path

import h5py

from aswaxs_live.reduction.analysis_h5 import file_sha256
from aswaxs_live.reduction.stage_markers import (
    ANALYSIS_FORMAT_VERSION,
    BACKGROUND_GROUP,
    AnalysisFileError,
    HISTORY_DATASET,
    REDUCTION_GROUP,
    STITCHING_GROUP,
    FileState,
    StageState,
    analysis_file_state,
    corrections_input_record,
    mark_stage_done,
    read_input_record,
    record_differences,
    record_sha256,
    reduction_input_record,
    software_version,
    stage_state,
)


def _make(path, *groups, version=None):
    with h5py.File(path, "w") as f:
        for g in groups:
            f.create_group(g)
        if version is not None:
            f.attrs["analysis_format_version"] = version
    return path


def _reduction_record(tmp_path, names=("a.h5", "b.h5")):
    d = tmp_path / "ExpA" / "Pil300K"
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for i, n in enumerate(names):
        p = d / n
        p.write_bytes(b"x" * (3 + 2 * i))
        files.append(p)
    poni = tmp_path / "c.poni"
    poni.write_text("poni")
    mask = tmp_path / "m.npy"
    mask.write_text("mask")
    rec = reduction_input_record(
        raw_files=files, dataset_path="entry/data", poni=poni, mask=mask, npt=100, unit="q_A^-1",
        monitor_key="mon", num_energies=2, num_groups=3, num_frames=4, outlier_zmax=3.0,
        delta_energy_percent=0.5,
    )
    return rec, poni


def _corr(**kw):
    args = dict(
        upstream_stage="stitching", upstream_record={"a": 1}, air_group=1, empty_group=3, gc_group=5,
        capillary_thickness=1.0, gc_thickness=0.1, gc_q_range=(0.1, 0.2), gc_reference="ref",
        asaxs_pairs=("a", "b"), subtract_fluorescence=False,
    )
    args.update(kw)
    return corrections_input_record(**args)


def test_file_state_missing_unreadable_older_current_newer(tmp_path):
    assert analysis_file_state(tmp_path / "none.h5") == FileState.MISSING
    junk = tmp_path / "junk.h5"
    junk.write_bytes(b"not an hdf5 file at all")
    assert analysis_file_state(junk) == FileState.UNREADABLE
    assert analysis_file_state(_make(tmp_path / "o.h5")) == FileState.OLDER
    assert analysis_file_state(_make(tmp_path / "c.h5", version=1)) == FileState.CURRENT
    assert analysis_file_state(_make(tmp_path / "n.h5", version=2)) == FileState.NEWER


def test_mark_stage_done_writes_marker_history_and_format_version(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/process_01_reduction/data/q", data=[1.0])
    rec = {"stage": "reduction", "x": 1}
    mark_stage_done(path, REDUCTION_GROUP, "reduction", rec)
    assert stage_state(path, REDUCTION_GROUP) == StageState.DONE
    assert read_input_record(path, REDUCTION_GROUP) == rec
    with h5py.File(path, "r") as f:
        assert f.attrs["analysis_format_version"] == ANALYSIS_FORMAT_VERSION == 1
        g = f[REDUCTION_GROUP]
        assert g.attrs["stage_name"] == "reduction"
        hist = [h.decode() if isinstance(h, bytes) else h for h in f[HISTORY_DATASET][()]]
    assert len(hist) == 1
    assert hist[0].endswith("| reduction | done | " + software_version())


def test_group_without_marker_is_not_done_in_current_file(tmp_path):
    path = _make(tmp_path / "a.h5", STITCHING_GROUP, version=1)
    assert stage_state(path, STITCHING_GROUP) == StageState.NOT_DONE


def test_older_file_stages_are_done_with_unknown_inputs(tmp_path):
    path = _make(tmp_path / "a.h5", "entry/process_01_reduction_v002")
    assert stage_state(path, REDUCTION_GROUP) == StageState.DONE_UNKNOWN_INPUTS


def test_marking_a_stage_in_an_older_file_keeps_it_older(tmp_path):
    path = _make(tmp_path / "a.h5", REDUCTION_GROUP, BACKGROUND_GROUP)
    mark_stage_done(path, BACKGROUND_GROUP, "corrections", {"stage": "corrections"})
    assert analysis_file_state(path) == FileState.OLDER
    assert stage_state(path, REDUCTION_GROUP) == StageState.DONE_UNKNOWN_INPUTS
    assert stage_state(path, BACKGROUND_GROUP) == StageState.DONE


def test_reduction_record_uses_folder_name_file_name_and_size(tmp_path):
    rec, poni = _reduction_record(tmp_path)
    assert rec["raw_files"] == [["ExpA", "a.h5", 3], ["ExpA", "b.h5", 5]]
    assert rec["poni_sha256"] == file_sha256(poni)
    assert rec["stage"] == "reduction"


def test_record_differences_messages(tmp_path):
    assert record_differences("corrections", _corr(empty_group=3), _corr(empty_group=4)) == [
        "corrections: file used empty_group 3, task says 4; redo analysis to apply"
    ]
    old, _ = _reduction_record(tmp_path / "x", ("a.h5", "b.h5", "c.h5"))
    new, _ = _reduction_record(tmp_path / "y", ("a.h5", "b.h5", "c.h5", "d.h5"))
    new["raw_files"][1][1] = "renamed.h5"
    old["poni_sha256"] = new["poni_sha256"] = "s"
    old["mask_sha256"] = new["mask_sha256"] = "s"
    new["raw_files"][2][2] = old["raw_files"][2][2]
    out = record_differences("reduction", old, new)
    assert out[-1] == "reduction: file used 3 raw files, task has 4 (2 differ); redo analysis to apply"
    assert record_differences("corrections", _corr(), _corr()) == []


def test_record_sha256_ignores_key_order():
    assert record_sha256({"a": 1, "b": [1, 2]}) == record_sha256({"b": [1, 2], "a": 1})


def _raw_file(tmp_path):
    path = tmp_path / "raw" / "scan.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/data/data", data=[[1.0, 2.0], [3.0, 4.0]])
    return path


def test_rewriting_a_stage_replaces_the_group(tmp_path):
    from aswaxs_live.reduction.analysis_h5 import write_process_group

    out = tmp_path / "analysis.h5"
    with h5py.File(out, "w") as f:
        f.create_group("entry")
    for value in (1.0, 2.0):
        name = write_process_group(
            out, "background_subtraction", "background_subtraction",
            {}, {}, {"x": value},
        )
        assert name == "/entry/process_02_background_subtraction"
    with h5py.File(out, "r") as f:
        assert list(f["entry"]) == ["process_02_background_subtraction"]
        assert f["entry/process_02_background_subtraction/data/x"][()] == 2.0


def test_rewriting_a_stage_removes_old_versioned_siblings(tmp_path):
    from aswaxs_live.reduction.analysis_h5 import write_process_group

    out = _make(tmp_path / "a.h5", "entry/process_02_background_subtraction",
                "entry/process_02_background_subtraction_v002")
    write_process_group(out, "background_subtraction", "background_subtraction", {}, {}, {})
    with h5py.File(out, "r") as f:
        assert list(f["entry"]) == ["process_02_background_subtraction"]


def test_new_analysis_file_is_current_format(tmp_path):
    from aswaxs_live.reduction.analysis_h5 import create_analysis_h5_from_data

    out = tmp_path / "analysis.h5"
    create_analysis_h5_from_data([_raw_file(tmp_path)], out)
    assert analysis_file_state(out) == FileState.CURRENT


def test_existing_older_file_is_not_upgraded_by_data_reference_refresh(tmp_path):
    from aswaxs_live.reduction.analysis_h5 import create_analysis_h5_from_data

    out = _make(tmp_path / "analysis.h5", "entry")
    assert analysis_file_state(out) == FileState.OLDER
    create_analysis_h5_from_data([_raw_file(tmp_path)], out, overwrite=False)
    assert analysis_file_state(out) == FileState.OLDER


def test_reducer_record_matches_queue_inputs(tmp_path):
    from aswaxs_live.reduction.aswaxs_sequence import (
        ManifestItem,
        build_parser,
        reduction_record_from_args,
    )

    raws = []
    for i in range(2):
        p = tmp_path / f"raw_{i}.h5"
        p.write_bytes(b"raw%d" % i)
        raws.append(p)
    poni = tmp_path / "cal.poni"
    poni.write_text("poni")
    mask = tmp_path / "mask.npy"
    mask.write_bytes(b"mask")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("")
    args = build_parser().parse_args(
        [
            "--manifest", str(manifest),
            "--poni", str(poni),
            "--mask", str(mask),
            "--num-energies", "1",
            "--num-groups", "1",
            "--num-frames", "2",
        ]
    )
    items = [ManifestItem(i, 0, 0, i, p) for i, p in enumerate(raws)]
    got = reduction_record_from_args(items, args, "SPDS")
    expected = reduction_input_record(
        raw_files=raws,
        dataset_path=args.dataset_path,
        poni=poni,
        mask=mask,
        npt=args.npt,
        unit=args.unit,
        monitor_key="SPDS",
        num_energies=1,
        num_groups=1,
        num_frames=2,
        outlier_zmax=build_parser().get_default("outlier_zmax"),
        delta_energy_percent=build_parser().get_default("delta_energy_percent"),
    )
    assert got == expected


def _run_write_sequence(tmp_path, monkeypatch, **kwargs):
    """Call the real _write_sequence_analysis_h5 with heavy collaborators stubbed.

    Stubbed: create_analysis_h5_from_data (makes an empty file), write_reduction_to_analysis_h5
    (creates the reduction group) and write_frame_stability_results (no-op).
    """
    from aswaxs_live.reduction import aswaxs_sequence as seq

    def fake_create(raw_paths, analysis_path, **kw):
        with h5py.File(analysis_path, "w") as f:
            f.create_group("entry/data_reference")

    def fake_write_reduction(analysis_path, *a, **kw):
        with h5py.File(analysis_path, "a") as f:
            f.create_group(REDUCTION_GROUP)
        return REDUCTION_GROUP

    monkeypatch.setattr(seq, "create_analysis_h5_from_data", fake_create)
    monkeypatch.setattr(seq, "write_reduction_to_analysis_h5", fake_write_reduction)
    monkeypatch.setattr(seq, "write_frame_stability_results", lambda *a, **kw: None)

    raw = tmp_path / "raw.h5"
    raw.write_bytes(b"raw")
    poni = tmp_path / "cal.poni"
    poni.write_text("poni")
    mask = tmp_path / "mask.npy"
    mask.write_bytes(b"mask")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("")
    args = seq.build_parser().parse_args(
        ["--manifest", str(manifest), "--poni", str(poni), "--mask", str(mask),
         "--num-energies", "1", "--num-groups", "1", "--num-frames", "1"]
    )
    analysis = tmp_path / "analysis.h5"
    seq._write_sequence_analysis_h5(
        analysis, manifest, [seq.ManifestItem(0, 0, 0, 0, raw)], [], [], args, "SPDS", "PIL300K",
        tmp_path / "summary.csv", **kwargs,
    )
    return analysis


def test_write_sequence_marks_done_by_default(tmp_path, monkeypatch):
    analysis = _run_write_sequence(tmp_path, monkeypatch)
    assert stage_state(analysis, REDUCTION_GROUP) == StageState.DONE
    assert read_input_record(analysis, REDUCTION_GROUP) is not None


def test_write_sequence_mark_done_false_leaves_unmarked(tmp_path, monkeypatch):
    analysis = _run_write_sequence(tmp_path, monkeypatch, mark_done=False)
    assert read_input_record(analysis, REDUCTION_GROUP) is None
    # The stub file carries no format version, so it reads as a legacy file: never DONE.
    assert stage_state(analysis, REDUCTION_GROUP) != StageState.DONE


def test_unrecognised_format_version_reads_as_newer(tmp_path):
    for version in ("not-a-number", "1.1", 1.5):
        path = _make(tmp_path / "a.h5", "entry/process_01_reduction", version=version)
        assert analysis_file_state(path) is FileState.NEWER, version


def test_whole_number_format_version_in_any_type_is_current(tmp_path):
    for version in (1, 1.0, "1"):
        path = _make(tmp_path / "a.h5", "entry/process_01_reduction", version=version)
        assert analysis_file_state(path) is FileState.CURRENT, version


def test_empty_file_reads_as_unreadable(tmp_path):
    path = tmp_path / "a.h5"
    path.write_bytes(b"")
    assert analysis_file_state(path) is FileState.UNREADABLE
    assert stage_state(path, REDUCTION_GROUP) is StageState.NOT_DONE


def test_hdf5_file_that_fails_to_open_raises_instead_of_unreadable(tmp_path, monkeypatch):
    import pytest

    path = _make(tmp_path / "a.h5", "entry/process_01_reduction", version=ANALYSIS_FORMAT_VERSION)
    real_file = h5py.File

    def locked(name, *args, **kwargs):
        if str(name) == str(path):
            raise OSError("unable to lock file")
        return real_file(name, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", locked)
    with pytest.raises(AnalysisFileError, match="nothing was deleted"):
        analysis_file_state(path)
    with pytest.raises(AnalysisFileError, match="unable to lock file"):
        stage_state(path, REDUCTION_GROUP)


def test_stage_state_traversal_failure_raises(tmp_path):
    import pytest

    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.attrs["analysis_format_version"] = ANALYSIS_FORMAT_VERSION
        f.create_dataset("entry", data=[1, 2, 3])  # "entry" is not a group
    with pytest.raises(AnalysisFileError, match="could not read"):
        stage_state(path, REDUCTION_GROUP)


SRC = Path(__file__).resolve().parents[1] / "src" / "aswaxs_live"


def test_software_version_is_the_version_declared_in_source():
    match = re.search(r'^__version__ = "([^"]+)"$', (SRC / "__init__.py").read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None, "aswaxs_live/__init__.py must declare __version__"
    assert software_version() == match.group(1)


def test_package_metadata_reads_the_source_version():
    pyproject = (SRC.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^dynamic = \["version"\]$', pyproject, re.MULTILINE)
    assert 'version = {attr = "aswaxs_live.__version__"}' in pyproject
    assert not re.search(r'^version = "', pyproject, re.MULTILINE)


def test_mark_stage_done_can_skip_the_history_line(tmp_path):
    path = _make(tmp_path / "a.h5", BACKGROUND_GROUP, STITCHING_GROUP, version=1)
    mark_stage_done(path, BACKGROUND_GROUP, "corrections", {"stage": "corrections"})
    mark_stage_done(path, STITCHING_GROUP, "corrections", {"stage": "corrections"}, history=False)
    assert stage_state(path, STITCHING_GROUP) == StageState.DONE
    with h5py.File(path, "r") as f:
        assert f[HISTORY_DATASET].shape == (1,)
