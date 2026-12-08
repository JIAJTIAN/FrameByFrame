import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from aswaxs_live.reduction import aswaxs_sequence as core
from aswaxs_live.reduction.frame_curves import FRAME_CURVES_GROUP, frame_curve_dir_for_raw
from aswaxs_live.tools.online_reducer.config import OnlineConfig
from aswaxs_live.tools.online_reducer.engine import OnlineReductionEngine, online_task_summary


SHAPE = (32, 32)


def _calibration(tmp_path: Path, npt: int = 50) -> OnlineConfig:
    poni = tmp_path / "cal" / "test.poni"
    mask = tmp_path / "cal" / "mask.npy"
    poni.parent.mkdir()
    AzimuthalIntegrator(dist=0.2, poni1=0.0016, poni2=0.0016, pixel1=0.0001, pixel2=0.0001).save(str(poni))
    np.save(mask, np.zeros(SHAPE, dtype=np.uint8))
    return OnlineConfig(
        pil300k_poni=str(poni), pil300k_mask=str(mask), eig1m_poni=str(poni), eig1m_mask=str(mask),
        npt=npt, file_ready_timeout_seconds=0.2,
    )


def _raw(tmp_path: Path, number: int, energy: float = 12.0, detector: str = "Pil300K") -> Path:
    path = tmp_path / "Beamtime" / "Sample_A" / detector / f"Sample_A_S_0007_{number:04d}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("entry/data/data", data=np.random.default_rng(number).poisson(50, SHAPE).astype(np.float32))
        nd = handle.create_group("entry/instrument/NDAttributes")
        nd.create_dataset("Mono_Energy", data=energy)
        nd.create_dataset("SPDS", data=100.0 + number)
        nd.create_dataset("WPDS", data=200.0 + number)
    return path


def _engine(config: OnlineConfig) -> tuple[OnlineReductionEngine, list[str], list[list[str]]]:
    engine = OnlineReductionEngine(config)
    errors: list[str] = []
    exported: list[list[str]] = []
    engine.error.connect(errors.append)
    engine.plan_exported.connect(lambda _det, paths: exported.append(paths))
    engine.initialize()
    return engine, errors, exported


def _offline(items, config: OnlineConfig, reuse: bool):
    args = argparse.Namespace(
        poni=config.pil300k_poni, mask=config.pil300k_mask, npt=config.npt, unit="q_A^-1",
        dataset_path=config.dataset_path, delta_energy_percent=1e-3, reuse_online_curves=reuse,
    )
    return core.reduce_manifest_frames(items, args, "SPDS")


def _items(paths):
    return [core.ManifestItem(sequence_index=i, energy_index=1, group_index=1, frame_index=i, path=p) for i, p in enumerate(paths, 1)]


def test_engine_appends_one_row_per_file_and_closes_plan_with_task_record(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, errors, exported = _engine(config)
    curves = []
    engine.curve_ready.connect(curves.append)
    engine.reset_detector("Pil300K", "7")
    raws = [_raw(tmp_path, n) for n in (1, 2, 3)]
    for raw in raws + [raws[0]]:  # duplicate message for the same file is ignored
        engine.process_file("Pil300K", str(raw), {"uid": f"event-{raw.name}"})
    engine.finalize_plan("Pil300K", "7")

    assert not errors
    expected = frame_curve_dir_for_raw(raws[0]) / "Sample_A_S7_Pil300K_frames_1d.h5"
    assert expected == tmp_path / "Beamtime" / "Extracted" / "Sample_A" / "Pil300K" / "Sample_A_S7_Pil300K_frames_1d.h5"
    assert exported == [[str(expected)]]
    assert len(curves) == 3
    with h5py.File(expected, "r") as handle:
        group = handle[FRAME_CURVES_GROUP]
        assert list(group["source_name"].asstr()[()]) == [r.name for r in raws]
        assert group["I"].shape == (3, 50) and group["I"].dtype == np.float32
        assert group["q_grids"].shape == (1, 50)  # same energy -> one shared q grid
        assert bool(np.all(group["exact"][()]))
        assert group.attrs["npt"] == 50
        task = handle["/entry/task"]
        assert task["workflow"][()].decode() == "online_1d"
        assert task["sequence/num_groups"][()] == 3
        assert task["acquisition/scan_id"][()].decode() == "7"
    # Nothing else is written anywhere: no session folders, logs or checkpoints.
    written = sorted(p for p in tmp_path.rglob("*") if p.is_file() and "Extracted" in p.parts)
    assert written == [expected]


def test_offline_reuse_matches_integrating_raw_images(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, errors, exported = _engine(config)
    engine.reset_detector("Pil300K", "7")
    # Frame 3 has readback jitter: the offline stabilizer snaps it to 12.0 keV.
    # Frame 4 is a real energy change.
    raws = [_raw(tmp_path, 1, 12.0), _raw(tmp_path, 2, 12.0), _raw(tmp_path, 3, 12.0000001), _raw(tmp_path, 4, 12.5)]
    for raw in raws:
        engine.process_file("Pil300K", str(raw), None)
    engine.finalize_plan("Pil300K", "7")
    assert not errors
    with h5py.File(exported[0][0], "r") as handle:
        group = handle[FRAME_CURVES_GROUP]
        assert list(group["q_grid_energy_kev"][()]) == [12.0, 12.5]  # jittered frame shares the 12.0 keV grid
        assert list(group["q_index"][()]) == [0, 0, 0, 1]

    fresh = _offline(_items(raws), config, reuse=False)
    reused = _offline(_items(raws), config, reuse=True)

    assert all((c.timing_seconds or {}).get("reused_online") for c in reused)
    # Online held 12.0 keV through frame 3's jitter, exactly as the offline stabilizer
    # does, so every reused curve is identical to integrating the raw image.
    for a, b in zip(fresh, reused):
        assert a.energy_kev == b.energy_kev
        assert a.monitor_value == b.monitor_value
        assert a.total_intensity == b.total_intensity
        for name in ("q", "intensity", "intensity_error", "normalized_intensity", "normalized_error"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_energy_difference_beyond_tolerance_is_integrated_not_reused(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, _, _ = _engine(config)
    raw = _raw(tmp_path, 1, 12.0)
    engine.process_file("Pil300K", str(raw), None)
    engine.shutdown()

    from aswaxs_live.reduction.frame_curves import frame_curve_lookup_for_args

    args = argparse.Namespace(
        poni=config.pil300k_poni, mask=config.pil300k_mask, npt=config.npt, unit="q_A^-1",
        dataset_path=config.dataset_path, delta_energy_percent=0.1, reuse_online_curves=True,
    )
    lookup = frame_curve_lookup_for_args(args, "SPDS")
    item = _items([raw])[0]
    # Offline run with a wide --delta-energy-percent 0.1: the previous frame's 12.01 keV
    # would be used for this 12.0 keV frame, 0.08 % away -> integrate from raw.
    assert core._reuse_online_curve(lookup, item, 12.01, 0.1, 0.0) is None
    # Within the reuse tolerance the row is used, with q scaled to the snapped energy.
    reused = core._reuse_online_curve(lookup, item, 12.00005, 0.1, 0.0)
    assert reused is not None and reused.energy_kev == 12.00005


def test_offline_ignores_online_rows_made_with_other_calibration(tmp_path: Path) -> None:
    config = _calibration(tmp_path, npt=50)
    engine, _, _ = _engine(config)
    raws = [_raw(tmp_path, n) for n in (1, 2)]
    for raw in raws:
        engine.process_file("Pil300K", str(raw), None)
    engine.shutdown()

    other = OnlineConfig(**{**config.__dict__, "npt": 60})
    curves = _offline(_items(raws), other, reuse=True)

    assert not any((c.timing_seconds or {}).get("reused_online") for c in curves)
    assert curves[0].q.size == 60


def test_request_stop_skips_files_still_queued(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, errors, _ = _engine(config)
    curves = []
    engine.curve_ready.connect(curves.append)
    engine.process_file("Pil300K", str(_raw(tmp_path, 1)), None)
    engine.request_stop()
    engine.process_file("Pil300K", str(_raw(tmp_path, 2)), None)
    engine.shutdown()

    assert not errors
    assert len(curves) == 1
    files = list((tmp_path / "Beamtime" / "Extracted").rglob("*_frames_1d.h5"))
    with h5py.File(files[0], "r") as handle:
        assert handle[FRAME_CURVES_GROUP]["I"].shape[0] == 1
        assert "task" in handle["entry"]


def test_unreadable_file_is_retried_then_reported(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, errors, _ = _engine(config)
    missing = tmp_path / "Beamtime" / "Sample_A" / "Pil300K" / "not_written_yet.h5"
    start = datetime.now(timezone.utc)
    engine.process_file("Pil300K", str(missing), None)
    waited = (datetime.now(timezone.utc) - start).total_seconds()

    assert len(errors) == 1 and "not ready (missing)" in errors[0]
    assert 0.15 <= waited < 1.0


def test_new_plan_starts_new_file_and_both_detectors_record_separately(tmp_path: Path) -> None:
    config = _calibration(tmp_path)
    engine, errors, _ = _engine(config)
    engine.reset_detector("Pil300K", "7")
    engine.reset_detector("Eig1M", "7")
    engine.process_file("Pil300K", str(_raw(tmp_path, 1)), None)
    engine.process_file("Eig1M", str(_raw(tmp_path, 1, detector="Eig1M")), None)
    engine.reset_detector("Pil300K", "8")
    engine.process_file("Pil300K", str(_raw(tmp_path, 2)), None)
    engine.shutdown()

    assert not errors
    names = sorted(p.name for p in (tmp_path / "Beamtime" / "Extracted").rglob("*_frames_1d.h5"))
    assert names == ["Sample_A_S7_Eig1M_frames_1d.h5", "Sample_A_S7_Pil300K_frames_1d.h5", "Sample_A_S8_Pil300K_frames_1d.h5"]


def test_online_and_offline_task_records_share_layout() -> None:
    from aswaxs_live.workflows.queue import _task_summary
    from aswaxs_live.workflows.task import TaskSpec

    now = datetime.now(timezone.utc)
    online = online_task_summary(OnlineConfig(), "Experiment", "7", ("Pil300K", "Eig1M"), 3, now, now)
    offline = _task_summary(TaskSpec("t", "raw", "out", 1, 1, 1, "", "", "", ""), 1.0, now.isoformat())

    assert set(online) - {"acquisition"} == set(offline)
    for key, value in offline.items():
        if isinstance(value, dict):
            assert set(online[key]) == set(value), key
    assert (online["workflow"], offline["workflow"]) == ("online_1d", "offline_queue")
