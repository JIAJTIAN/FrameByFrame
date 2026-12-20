"""Queue continue/redo behaviour: finished stages are kept, differences are warned."""

from __future__ import annotations

import shutil
from pathlib import Path

import re

import h5py
import numpy as np
import pytest

from aswaxs_live.reduction import aswaxs_sequence
from aswaxs_live.reduction.analysis_h5 import write_reduction_to_analysis_h5
from aswaxs_live.reduction.stage_markers import (
    ASAXS_OUTPUTS_GROUP,
    BACKGROUND_GROUP,
    GC_GROUP,
    HISTORY_DATASET,
    REDUCTION_GROUP,
    STITCHING_GROUP,
    FileState,
    StageState,
    analysis_file_state,
    mark_stage_done,
    stage_state,
)
from aswaxs_live.workflows import queue
from aswaxs_live.workflows.queue import (
    AsaxsPair,
    TaskSpec,
    _detector_batch_command,
    detector_raw_files,
    detector_reduction_record,
    record_task_run_timing,
    run_task,
)

OLDER_NOTE = "older analysis file: stages kept, inputs not recorded"
HASH = re.compile(r"[0-9a-f]{64}")
NUM_GROUPS = 6
EXPECTED = NUM_GROUPS  # 1 energy x 6 groups x 1 frame
# Eig1M starts at 0.1 (not 0.2) so the real stitcher finds points inside DEFAULT_OVERLAP_Q_MAX = 0.2.
Q_RANGES = {"Pil300K": (0.005, 0.3), "Eig1M": (0.1, 3.0)}


def _raw_files(folder: Path, numbers) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in numbers:
        path = folder / f"scan_{number}.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("entry/data/data", data=np.full((4, 4), float(number), dtype=np.float32))
        paths.append(path)
    return paths


def _make_task(
    tmp_path: Path,
    *,
    detector_mode: str = "both",
    reduction_mode: str = "asaxs",
    selected: bool = True,
    extra_files: int = 0,
) -> TaskSpec:
    raw = tmp_path / "Exp"
    numbers = range(5, 5 + EXPECTED + extra_files)
    files = {detector: _raw_files(raw / detector, numbers) for detector in ("Pil300K", "Eig1M")}
    calib = tmp_path / "calib"
    calib.mkdir(exist_ok=True)
    for name in ("pil.poni", "pil_mask.edf", "eig.poni", "eig_mask.edf"):
        (calib / name).write_text(name, encoding="utf-8")
    return TaskSpec(
        task_name="demo",
        raw_folder=str(raw),
        output_dir=str(tmp_path / "out"),
        num_energies=1,
        num_groups=NUM_GROUPS,
        num_frames=1,
        pil300k_poni=str(calib / "pil.poni"),
        pil300k_mask=str(calib / "pil_mask.edf"),
        eig1m_poni=str(calib / "eig.poni"),
        eig1m_mask=str(calib / "eig_mask.edf"),
        pil300k_files=[str(p) for p in files["Pil300K"]] if selected else [],
        eig1m_files=[str(p) for p in files["Eig1M"]] if selected else [],
        detector_mode=detector_mode,
        reduction_mode=reduction_mode,
        asaxs_pairs=[AsaxsPair("sampleA", 5, 6)],
        pil300k_count=EXPECTED + (0 if selected else extra_files),
        eig1m_count=EXPECTED + (0 if selected else extra_files),
        cores=2,
    )


def _write_detector_file(task: TaskSpec, detector: str) -> None:
    path = task.detector_analysis_h5_path(detector)
    path.parent.mkdir(parents=True, exist_ok=True)
    q_lo, q_hi = Q_RANGES[detector]
    q = np.linspace(q_lo, q_hi, 200)
    curve = 1.0 / (1.0 + (q * 20.0) ** 2) + 0.01
    intensity = np.vstack([curve, 2.0 * curve])
    raw = detector_raw_files(task, detector)[0]
    write_reduction_to_analysis_h5(
        path,
        raw,
        q,
        intensity,
        0.01 * intensity,
        {
            "input_data_path": "entry/data/data",
            "energy": np.array([11.9, 11.9]),
            "energy_index": np.array([1, 1]),
            "group_index": np.array([1, 2]),
            "n_total_frames": EXPECTED,
            "n_accepted_frames": EXPECTED,
            "n_rejected_frames": 0,
        },
        {"integration_method": "pyFAI.integrate1d", "detector": detector},  # the real reducer records its detector
    )
    mark_stage_done(path, REDUCTION_GROUP, "reduction", detector_reduction_record(task, detector))


def _write_dat(output_dir: Path, name: str) -> Path:
    folder = output_dir / "ASWAXS format" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "energy_001.dat"
    path.write_text("q I sigma\n", encoding="utf-8")
    return path


class Calls:
    def __init__(self) -> None:
        self.reducers: list[tuple[str, ...]] = []
        self.stitch = 0
        self.corrections = 0
        self.single_corrections = 0
        self.export = 0


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    record = Calls()

    def fake_reducers(task, log, should_stop, progress, detectors):
        record.reducers.append(tuple(detectors))
        for detector in detectors:
            _write_detector_file(task, detector)

    real_stitch = queue.update_live_stitched_averages

    def spy_stitch(*args, **kwargs):
        record.stitch += 1
        return real_stitch(*args, **kwargs)

    def fake_corrections(combined, settings):
        record.corrections += 1
        with h5py.File(combined, "a") as handle:
            entry = handle.require_group("entry")
            for name in ("process_02_background_subtraction", "process_03_glassy_carbon_normalization", "asaxs_outputs"):
                if name in entry:  # replaced, as the real writer does
                    del entry[name]
            entry.create_group("process_02_background_subtraction")
            if settings.gc_group is not None:
                entry.create_group("process_03_glassy_carbon_normalization")
            outputs = entry.create_group("asaxs_outputs")
            for pair in settings.asaxs_pairs:
                outputs.create_group(pair.split(":")[0])
        for pair in settings.asaxs_pairs:
            _write_dat(Path(combined).parent, pair.split(":")[0])
        return True

    def fake_single_corrections(task, detector):
        record.single_corrections += 1
        with h5py.File(task.combined_h5_path(), "a") as handle:
            handle.require_group("entry").create_group("asaxs_outputs").create_group("sampleA")
        _write_dat(task.output_path, "sampleA")

    def fake_export(path, saxs_output_name=None, force_saxs=False, saxs_group_names=None):
        record.export += 1
        return [_write_dat(Path(path).parent, saxs_output_name or "sampleA")]

    monkeypatch.setattr(queue, "_run_detector_reducers_parallel", fake_reducers)
    monkeypatch.setattr(queue, "update_live_stitched_averages", spy_stitch)
    monkeypatch.setattr(queue, "write_stitched_asaxs_outputs", fake_corrections)
    monkeypatch.setattr(queue, "_write_single_detector_asaxs_outputs", fake_single_corrections)
    monkeypatch.setattr(queue, "export_analysis_h5_to_xanos_format", fake_export)
    return record


def _first_run(task: TaskSpec, calls: Calls) -> None:
    assert run_task(task, lambda _m: None) == []
    calls.__init__()


def test_second_run_skips_everything_and_returns_no_warnings(tmp_path, calls):
    task = _make_task(tmp_path)
    assert run_task(task, lambda _m: None) == []
    assert calls.reducers == [("Pil300K", "Eig1M")]
    assert calls.stitch == 1 and calls.corrections == 1
    combined = task.combined_h5_path()
    for group in (STITCHING_GROUP, BACKGROUND_GROUP, GC_GROUP, ASAXS_OUTPUTS_GROUP):
        assert stage_state(combined, group) is StageState.DONE
    before = (combined.stat().st_mtime_ns, combined.read_bytes())
    calls.__init__()

    messages: list[str] = []
    assert run_task(task, messages.append) == []

    assert calls.reducers == []
    assert calls.stitch == 0
    assert calls.corrections == 0
    assert calls.export == 0
    assert (combined.stat().st_mtime_ns, combined.read_bytes()) == before


def test_changed_empty_group_keeps_corrections_and_warns(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    task.empty_group = 4

    messages: list[str] = []
    warnings = run_task(task, messages.append)

    expected = "corrections: file used empty_group 3, task says 4; redo analysis to apply"
    assert warnings == [expected]
    assert f"demo: warning: {expected}" in messages
    assert calls.corrections == 0
    assert calls.reducers == []


def test_unfinished_reduction_is_rerun(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    with h5py.File(task.detector_analysis_h5_path("Pil300K"), "a") as handle:
        del handle[REDUCTION_GROUP].attrs["stage_status"]
    stitched_before = task.combined_h5_path().read_bytes()

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == [("Pil300K",)]
    assert calls.stitch == 0
    assert calls.corrections == 0
    assert task.combined_h5_path().read_bytes() == stitched_before
    assert warnings == ["stitching: Pil300K reduction changed since stitching; redo analysis to apply"]


def test_unreadable_detector_file_is_rebuilt(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    task.detector_analysis_h5_path("Eig1M").write_bytes(b"this is not hdf5" * 64)

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == [("Eig1M",)]
    assert stage_state(task.detector_analysis_h5_path("Eig1M"), REDUCTION_GROUP) is StageState.DONE
    assert warnings == ["stitching: Eig1M reduction changed since stitching; redo analysis to apply"]


def _strip_markers(path: Path) -> None:
    with h5py.File(path, "a") as handle:
        handle.attrs.pop("analysis_format_version", None)

        def visit(_name, obj):
            for attr in ("stage_status", "stage_name", "stage_method_version", "software_version", "input_record", "finished_at"):
                obj.attrs.pop(attr, None)

        handle.visititems(visit)


def test_older_files_are_kept_with_one_note(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    files = [task.detector_analysis_h5_path("Pil300K"), task.detector_analysis_h5_path("Eig1M"), task.combined_h5_path()]
    for path in files:
        _strip_markers(path)

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == []
    assert calls.stitch == 0 and calls.corrections == 0 and calls.export == 0
    assert sorted(warnings) == sorted(
        [f"Pil300K: {OLDER_NOTE}", f"Eig1M: {OLDER_NOTE}", f"combined: {OLDER_NOTE}"]
    )


def test_newer_file_is_left_untouched(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    combined = task.combined_h5_path()
    with h5py.File(combined, "a") as handle:
        handle.attrs["analysis_format_version"] = 2
    before = combined.read_bytes()

    fractions: list[float] = []
    warnings = run_task(task, lambda _m: None, progress=lambda fraction, _label: fractions.append(fraction))
    record_task_run_timing(task, 1.0, "2026-12-08T00:00:00+00:00")

    assert warnings == [
        "combined analysis file was written by newer FrameByFrame; redo analysis or update the software"
    ]
    assert calls.reducers == [] and calls.stitch == 0 and calls.corrections == 0 and calls.export == 0
    assert combined.read_bytes() == before
    assert fractions[-1] == 1.0


def test_unrecognised_format_version_is_left_untouched_like_newer(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    combined = task.combined_h5_path()
    with h5py.File(combined, "a") as handle:
        handle.attrs["analysis_format_version"] = "1.1"
    before = combined.read_bytes()

    warnings = run_task(task, lambda _m: None)

    assert warnings == [
        "combined analysis file was written by newer FrameByFrame; redo analysis or update the software"
    ]
    assert calls.stitch == 0 and calls.corrections == 0 and calls.export == 0
    assert combined.read_bytes() == before


@pytest.mark.parametrize("which", ["Pil300K", "combined"])
def test_hdf5_file_that_fails_to_open_stops_the_task_and_deletes_nothing(tmp_path, calls, monkeypatch, which):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    target = task.combined_h5_path() if which == "combined" else task.detector_analysis_h5_path(which)
    before = target.read_bytes()
    real_file = h5py.File

    def locked(name, *args, **kwargs):
        if Path(str(name)).resolve() == target.resolve():
            raise OSError("unable to lock file, errno = 33")
        return real_file(name, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", locked)
    with pytest.raises(RuntimeError, match="nothing was deleted") as raised:
        run_task(task, lambda _m: None)

    assert str(target) in str(raised.value)
    assert target.read_bytes() == before
    assert calls.reducers == [] and calls.stitch == 0 and calls.corrections == 0


def test_newer_detector_file_skips_later_stages(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    detector_file = task.detector_analysis_h5_path("Eig1M")
    with h5py.File(detector_file, "a") as handle:
        handle.attrs["analysis_format_version"] = 2
    task.combined_h5_path().unlink()
    detector_before = detector_file.read_bytes()

    warnings = run_task(task, lambda _m: None)

    assert warnings == [
        "Eig1M analysis file was written by newer FrameByFrame; redo analysis or update the software"
    ]
    assert calls.reducers == [] and calls.stitch == 0 and calls.corrections == 0
    assert not task.combined_h5_path().exists()
    assert detector_file.read_bytes() == detector_before


def test_changed_poni_file_is_named_without_hashes(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    Path(task.pil300k_poni).write_text("recalibrated", encoding="utf-8")
    Path(task.eig1m_mask).write_text("new mask", encoding="utf-8")

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == []
    assert warnings == [
        "Pil300K reduction: PONI file changed since reduction; redo analysis to apply",
        "Eig1M reduction: mask file changed since reduction; redo analysis to apply",
    ]


def test_unparseable_stored_record_gives_one_line(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    with h5py.File(task.detector_analysis_h5_path("Pil300K"), "a") as handle:
        handle[REDUCTION_GROUP].attrs["input_record"] = "{not json"
    with h5py.File(task.combined_h5_path(), "a") as handle:
        handle[ASAXS_OUTPUTS_GROUP].attrs["input_record"] = "{not json"

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == [] and calls.stitch == 0 and calls.corrections == 0
    assert warnings == [
        "Pil300K reduction: stored inputs unreadable; redo analysis to apply",
        "stitching: Pil300K reduction changed since stitching; redo analysis to apply",
        "corrections: stored inputs unreadable; redo analysis to apply",
    ]


def test_two_detectors_without_gc_group_do_not_require_gc_stage(tmp_path, calls):
    task = _make_task(tmp_path)
    task.gc_group = None
    _first_run(task, calls)
    combined = task.combined_h5_path()
    assert stage_state(combined, GC_GROUP) is StageState.NOT_DONE

    assert run_task(task, lambda _m: None) == []

    assert calls.corrections == 0 and calls.stitch == 0 and calls.reducers == []


def test_crash_inside_corrections_reruns_corrections_only(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    combined = task.combined_h5_path()
    with h5py.File(combined, "r") as handle:
        stitched_record = handle[STITCHING_GROUP].attrs["input_record"]
    with h5py.File(combined, "a") as handle:
        del handle[GC_GROUP].attrs["stage_status"]  # as if the run stopped between corrections markers

    assert run_task(task, lambda _m: None) == []

    assert calls.reducers == [] and calls.stitch == 0
    assert calls.corrections == 1
    for group in (STITCHING_GROUP, BACKGROUND_GROUP, GC_GROUP, ASAXS_OUTPUTS_GROUP):
        assert stage_state(combined, group) is StageState.DONE
    with h5py.File(combined, "r") as handle:
        assert handle[STITCHING_GROUP].attrs["input_record"] == stitched_record


def test_redo_deletes_and_runs_everything(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)

    assert run_task(task, lambda _m: None, redo=True) == []

    assert calls.reducers == [("Pil300K", "Eig1M")]
    assert calls.stitch == 1
    assert calls.corrections == 1


def test_changed_reduction_setting_is_warned_not_redone(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    task.npt = 500

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == []
    assert warnings == [
        "Pil300K reduction: file used npt 1000, task says 500; redo analysis to apply",
        "Eig1M reduction: file used npt 1000, task says 500; redo analysis to apply",
    ]


def _remark(path: Path, group: str, stage: str, **changes) -> None:
    from aswaxs_live.reduction.stage_markers import read_input_record

    mark_stage_done(path, group, stage, {**read_input_record(path, group), **changes})


def test_changed_detector_record_warns_stitching_without_hashes(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    _remark(task.detector_analysis_h5_path("Pil300K"), REDUCTION_GROUP, "reduction", npt=999)

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == [] and calls.stitch == 0
    assert warnings == [
        "Pil300K reduction: file used npt 999, task says 1000; redo analysis to apply",
        "stitching: Pil300K reduction changed since stitching; redo analysis to apply",
    ]
    assert not any(HASH.search(text) for text in warnings)


def test_rerun_and_changed_detector_give_one_stitching_line(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    with h5py.File(task.detector_analysis_h5_path("Pil300K"), "a") as handle:
        del handle[REDUCTION_GROUP].attrs["stage_status"]
    task.npt = 999  # the rerun writes a different record, so the stored sha also differs

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == [("Pil300K",)]
    assert warnings == [
        "Eig1M reduction: file used npt 1000, task says 999; redo analysis to apply",
        "stitching: Pil300K reduction changed since stitching; redo analysis to apply",
    ]


def test_changed_stitching_record_warns_corrections_without_hashes(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    _remark(task.combined_h5_path(), STITCHING_GROUP, "stitching", overlap_q_max=0.15)
    task.empty_group = 4

    warnings = run_task(task, lambda _m: None)

    assert calls.stitch == 0 and calls.corrections == 0
    assert warnings == [
        "stitching: file used overlap_q_max 0.15, task says 0.2; redo analysis to apply",
        "corrections: stitching changed since corrections; redo analysis to apply",
        "corrections: file used empty_group 3, task says 4; redo analysis to apply",
    ]
    assert not any(HASH.search(text) for text in warnings)


def test_folder_mode_record_matches_first_n_sorted_files(tmp_path):
    task = _make_task(tmp_path, selected=False, extra_files=3)
    folder = task.detector_dir("Pil300K")

    files = detector_raw_files(task, "Pil300K")

    assert [p.name for p in files] == [f"scan_{n}.h5" for n in range(5, 5 + EXPECTED)]
    assert files == [(folder / f"scan_{n}.h5").resolve() for n in range(5, 5 + EXPECTED)]


def test_folder_mode_matches_reducer_manifest(tmp_path):
    task = _make_task(tmp_path, selected=False, extra_files=3)
    output_dir = task.detector_output_dir("Pil300K")
    output_dir.mkdir(parents=True)
    cmd = _detector_batch_command(task, "Pil300K", task.pil300k_poni, task.pil300k_mask, output_dir, 1)
    args = aswaxs_sequence.build_parser().parse_args(cmd[4:])
    manifest = aswaxs_sequence.create_manifest_from_sequence(args, output_dir)
    items = aswaxs_sequence.read_manifest(manifest)

    assert [item.path for item in items] == detector_raw_files(task, "Pil300K")
    assert aswaxs_sequence.reduction_record_from_args(items, args, args.monitor_key) == detector_reduction_record(task, "Pil300K")


def test_selected_files_record_matches_reducer_record(tmp_path):
    task = _make_task(tmp_path)
    for detector, poni, mask in (
        ("Pil300K", task.pil300k_poni, task.pil300k_mask),
        ("Eig1M", task.eig1m_poni, task.eig1m_mask),
    ):
        output_dir = task.detector_output_dir(detector)
        output_dir.mkdir(parents=True)
        cmd = _detector_batch_command(task, detector, poni, mask, output_dir, 1)
        args = aswaxs_sequence.build_parser().parse_args(cmd[4:])
        items = aswaxs_sequence.read_manifest(Path(args.manifest))

        reducer_record = aswaxs_sequence.reduction_record_from_args(items, args, args.monitor_key)

        assert reducer_record == detector_reduction_record(task, detector)


def test_saxs_only_single_detector_second_run_writes_nothing(tmp_path, calls):
    task = _make_task(tmp_path, detector_mode="pil300k", reduction_mode="saxs")
    assert run_task(task, lambda _m: None) == []
    assert calls.reducers == [("Pil300K",)]
    assert calls.export == 1
    combined = task.combined_h5_path()
    assert stage_state(combined, REDUCTION_GROUP) is StageState.DONE
    before = combined.stat().st_mtime_ns
    calls.__init__()

    assert run_task(task, lambda _m: None) == []

    assert calls.reducers == []
    assert calls.export == 0
    assert combined.stat().st_mtime_ns == before


def test_saxs_only_missing_dat_is_exported_again(tmp_path, calls):
    task = _make_task(tmp_path, detector_mode="pil300k", reduction_mode="saxs")
    _first_run(task, calls)
    for path in (task.output_path / "ASWAXS format").rglob("*.dat"):
        path.unlink()

    assert run_task(task, lambda _m: None) == []

    assert calls.export == 1
    assert calls.reducers == []


def test_one_detector_asaxs_second_run_keeps_corrections(tmp_path, calls):
    task = _make_task(tmp_path, detector_mode="eig1m")
    assert run_task(task, lambda _m: None) == []
    assert calls.reducers == [("Eig1M",)]
    assert calls.single_corrections == 1
    combined = task.combined_h5_path()
    assert stage_state(combined, ASAXS_OUTPUTS_GROUP) is StageState.DONE
    before = combined.read_bytes()
    calls.__init__()

    assert run_task(task, lambda _m: None) == []

    assert calls.reducers == [] and calls.single_corrections == 0 and calls.export == 0
    assert combined.read_bytes() == before


def test_one_detector_rerun_warns_combined_copy(tmp_path, calls):
    task = _make_task(tmp_path, detector_mode="eig1m")
    _first_run(task, calls)
    with h5py.File(task.detector_analysis_h5_path("Eig1M"), "a") as handle:
        del handle[REDUCTION_GROUP].attrs["stage_status"]

    warnings = run_task(task, lambda _m: None)

    assert calls.reducers == [("Eig1M",)] and calls.single_corrections == 0
    assert warnings == ["combined: Eig1M reduction changed since the combined copy; redo analysis to apply"]


# ---- a crash while stitching never looks finished ----

def _failing_stitch(seen: dict, failure: str, leftover: Path):
    """Write part of the stitched result, note how the file reads at that moment, then fail."""

    def fake(*_args, **kwargs):
        combined = Path(kwargs["combined_h5_path"])
        with h5py.File(combined, "a") as handle:
            handle.require_group("entry/stitched_averages/curves/demo_curve_001")
        seen["file"] = analysis_file_state(combined)
        seen["stitching"] = stage_state(combined, STITCHING_GROUP)
        shutil.copy2(combined, leftover)  # what a killed process would leave behind
        if failure == "raise":
            raise RuntimeError("simulated crash mid-stitch")
        return None

    return fake


@pytest.mark.parametrize("failure", ["raise", "none"])
def test_failed_stitching_leaves_no_file_that_reads_finished(tmp_path, calls, monkeypatch, failure):
    task = _make_task(tmp_path)
    combined = task.combined_h5_path()
    seen: dict = {}
    spy = queue.update_live_stitched_averages
    monkeypatch.setattr(queue, "update_live_stitched_averages", _failing_stitch(seen, failure, tmp_path / "leftover.h5"))
    expected_error = "simulated crash mid-stitch" if failure == "raise" else "No stitched output was produced"

    with pytest.raises(RuntimeError, match=expected_error):
        run_task(task, lambda _m: None)

    # Halfway through stitching the file already reads as a current file with stitching unfinished.
    assert seen == {"file": FileState.CURRENT, "stitching": StageState.NOT_DONE}
    assert not combined.exists()  # the half-written file this run created is removed
    monkeypatch.setattr(queue, "update_live_stitched_averages", spy)
    calls.__init__()

    assert run_task(task, lambda _m: None) == []

    assert calls.reducers == [] and calls.stitch == 1 and calls.corrections == 1
    assert stage_state(combined, STITCHING_GROUP) is StageState.DONE


def test_file_left_by_a_killed_stitching_run_is_stitched_again(tmp_path, calls, monkeypatch):
    task = _make_task(tmp_path)
    combined = task.combined_h5_path()
    leftover = tmp_path / "leftover.h5"
    spy = queue.update_live_stitched_averages
    monkeypatch.setattr(queue, "update_live_stitched_averages", _failing_stitch({}, "raise", leftover))
    with pytest.raises(RuntimeError):
        run_task(task, lambda _m: None)
    shutil.copy2(leftover, combined)  # the process died before it could clean up
    monkeypatch.setattr(queue, "update_live_stitched_averages", spy)
    calls.__init__()

    warnings = run_task(task, lambda _m: None)

    assert warnings == []  # no "older analysis file" note: the leftover is not an older file
    assert calls.stitch == 1 and calls.corrections == 1
    assert stage_state(combined, STITCHING_GROUP) is StageState.DONE


# ---- a combined file made with another detector set or reduction mode is kept ----

def _assert_combined_kept(task: TaskSpec, calls: Calls, before: bytes, warnings: list[str], expected: list[str]) -> None:
    record_task_run_timing(task, 1.0, "2026-12-08T00:00:00+00:00")
    assert warnings == expected
    assert task.combined_h5_path().read_bytes() == before
    assert calls.reducers == [] and calls.stitch == 0
    assert calls.corrections == 0 and calls.single_corrections == 0 and calls.export == 0


def _layout_warning(old: str, new: str) -> str:
    return f"combined: file was made with {old}, task says {new}; redo analysis to apply"


@pytest.mark.parametrize(
    ("old_mode", "new_mode", "old_label", "new_label"),
    [
        ("both", "pil300k", "Pil300K + Eig1M", "Pil300K"),
        ("pil300k", "both", "Pil300K", "Pil300K + Eig1M"),
        ("pil300k", "eig1m", "Pil300K", "Eig1M"),
    ],
)
def test_changed_detector_mode_keeps_the_combined_file(tmp_path, calls, old_mode, new_mode, old_label, new_label):
    task = _make_task(tmp_path, detector_mode=old_mode)
    _first_run(task, calls)
    before = task.combined_h5_path().read_bytes()
    task.detector_mode = new_mode
    messages: list[str] = []

    warnings = run_task(task, messages.append)

    expected = _layout_warning(old_label, new_label)
    _assert_combined_kept(task, calls, before, warnings, [expected])
    assert f"demo: warning: {expected}" in messages


@pytest.mark.parametrize("detector_mode", ["both", "pil300k"])
def test_asaxs_file_is_kept_when_task_becomes_saxs_only(tmp_path, calls, detector_mode):
    task = _make_task(tmp_path, detector_mode=detector_mode)
    _first_run(task, calls)
    before = task.combined_h5_path().read_bytes()
    task.reduction_mode = "saxs"

    warnings = run_task(task, lambda _m: None)

    _assert_combined_kept(task, calls, before, warnings, [_layout_warning("ASAXS corrections", "SAXS-only")])


def test_detector_and_mode_change_are_both_reported(tmp_path, calls):
    task = _make_task(tmp_path)
    _first_run(task, calls)
    before = task.combined_h5_path().read_bytes()
    task.detector_mode = "eig1m"
    task.reduction_mode = "saxs"

    warnings = run_task(task, lambda _m: None)

    _assert_combined_kept(
        task,
        calls,
        before,
        warnings,
        [_layout_warning("Pil300K + Eig1M", "Eig1M"), _layout_warning("ASAXS corrections", "SAXS-only")],
    )


def test_combined_detector_found_from_detector_file_when_parameters_lack_it(tmp_path, calls):
    task = _make_task(tmp_path, detector_mode="pil300k")
    _first_run(task, calls)
    combined = task.combined_h5_path()
    with h5py.File(combined, "a") as handle:
        del handle[f"{REDUCTION_GROUP}/parameters/detector"]
    before = combined.read_bytes()
    task.detector_mode = "eig1m"

    warnings = run_task(task, lambda _m: None)

    _assert_combined_kept(task, calls, before, warnings, [_layout_warning("Pil300K", "Eig1M")])


@pytest.mark.parametrize("detector_mode", ["both", "pil300k"])
def test_saxs_only_file_gets_corrections_when_task_becomes_asaxs(tmp_path, calls, detector_mode):
    task = _make_task(tmp_path, detector_mode=detector_mode, reduction_mode="saxs")
    _first_run(task, calls)
    combined = task.combined_h5_path()
    upstream = STITCHING_GROUP if detector_mode == "both" else REDUCTION_GROUP
    with h5py.File(combined, "r") as handle:
        upstream_record = handle[upstream].attrs["input_record"]
    task.reduction_mode = "asaxs"

    assert run_task(task, lambda _m: None) == []

    assert calls.reducers == [] and calls.stitch == 0
    assert calls.corrections + calls.single_corrections == 1
    assert stage_state(combined, ASAXS_OUTPUTS_GROUP) is StageState.DONE
    with h5py.File(combined, "r") as handle:
        assert handle[upstream].attrs["input_record"] == upstream_record


def test_corrections_add_one_history_line(tmp_path, calls):
    task = _make_task(tmp_path)
    assert run_task(task, lambda _m: None) == []

    with h5py.File(task.combined_h5_path(), "r") as handle:
        history = [line.decode() if isinstance(line, bytes) else line for line in handle[HISTORY_DATASET][()]]

    assert [line.split(" | ")[1] for line in history] == ["stitching", "corrections"]


# ---- dashboard: Redo Analysis, continue by default, warning count ----

def _qt_app():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from aswaxs_live.app.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _run_runner(dashboard, task, **kwargs):
    runner = dashboard.TaskRunner([task], [0], [0], **kwargs)
    finished = []
    runner.task_finished.connect(lambda *args: finished.append(args))
    runner.run()
    return finished


def test_runner_passes_redo_and_reports_warning_count(tmp_path, monkeypatch):
    _qt_app()
    from aswaxs_live.app import dashboard

    seen = {}

    def fake_run_task(task, log, **kwargs):
        seen.update(kwargs)
        return ["a", "b"]

    monkeypatch.setattr(dashboard, "run_task", fake_run_task)
    monkeypatch.setattr(dashboard, "record_task_run_timing", lambda *a, **k: None)
    finished = _run_runner(dashboard, _make_task(tmp_path), redo=True)

    assert seen["redo"] is True
    assert finished[0][1] is True and finished[0][2] == "Complete with 2 warning(s)"


def test_runner_reports_complete_without_warnings(tmp_path, monkeypatch):
    _qt_app()
    from aswaxs_live.app import dashboard

    monkeypatch.setattr(dashboard, "run_task", lambda task, log, **kw: [])
    monkeypatch.setattr(dashboard, "record_task_run_timing", lambda *a, **k: None)
    finished = _run_runner(dashboard, _make_task(tmp_path))
    assert finished[0][2] == "Complete"


def test_runner_shows_analysis_file_error_text_not_traceback(tmp_path, monkeypatch):
    _qt_app()
    from aswaxs_live.app import dashboard
    from aswaxs_live.reduction.stage_markers import AnalysisFileError

    def boom(task, log, **kwargs):
        raise AnalysisFileError("could not open x.h5; nothing was deleted")

    monkeypatch.setattr(dashboard, "run_task", boom)
    finished = _run_runner(dashboard, _make_task(tmp_path))
    assert finished[0][1] is False
    assert finished[0][2] == "could not open x.h5; nothing was deleted"


def _window(tmp_path, monkeypatch):
    _qt_app()
    from aswaxs_live.app import dashboard

    monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "builder.json")
    monkeypatch.setattr(dashboard, "DEFAULT_QUEUE_PATH", tmp_path / "queue.json")
    window = dashboard.DashboardWindow()
    window.tasks = [_make_task(tmp_path)]
    window.refresh_queue(select_row=0)
    window.queue_table.selectRow(0)
    return window


def test_redo_analysis_asks_before_deleting(tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(window, "_start_runner", lambda *a, **k: calls.append((a, k)))
    answer = {"value": False}
    asked = []
    monkeypatch.setattr(window, "_confirm_redo", lambda names: asked.append(names) or answer["value"])

    window.redo_selected()
    assert calls == [] and asked == [["demo"]]

    answer["value"] = True
    window.redo_selected()
    assert len(calls) == 1 and calls[0][1]["redo"] is True
    assert window.redo_selected_action.text() == "Redo Analysis"


def test_run_task_action_continues(tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(window, "_start_runner", lambda *a, **k: calls.append((a, k)))
    window.run_selected()
    assert len(calls) == 1 and calls[0][1].get("redo", False) is False


def test_window_starts_with_continue_not_redo(tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    assert window._run_is_redo is False


def test_no_ready_tasks_notice_points_to_redo_analysis(tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    window.tasks[0].status = "Complete"
    notices = []
    monkeypatch.setattr(window, "_queue_command_notice", notices.append)

    window.run_all()

    assert notices == ["No Ready tasks to run. Use Redo Analysis to rerun a selected completed task."]
