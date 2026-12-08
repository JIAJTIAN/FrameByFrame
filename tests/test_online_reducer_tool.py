from pathlib import Path

import numpy as np
import h5py
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from aswaxs_live.tools.online_reducer.config import OnlineConfig
from aswaxs_live.tools.online_reducer.engine import ensure_v6_importable
from aswaxs_live.tools.online_reducer.session import OnlineCurveStore
from aswaxs_live.tools.online_reducer.zmq_receiver import parse_zmq_message


def test_online_reducer_uses_beamline_image_path_contract() -> None:
    result = parse_zmq_message(b'{"image_path":"Y:\\\\run\\\\Pil300K\\\\frame_001.h5"}')
    assert result is not None
    doc_type, doc_body = result
    assert doc_type == "image_path"
    assert Path(doc_body["image_path"]).name == "frame_001.h5"


def test_online_reducer_rejects_missing_image_path() -> None:
    try:
        parse_zmq_message('{"other": 1}')
    except ValueError as exc:
        assert "image_path" in str(exc)
    else:
        raise AssertionError("missing image_path was accepted")


def test_online_reducer_config_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    OnlineConfig(sample_name="demo", file_ready_timeout_seconds=1.5).save(path)

    actual = OnlineConfig.load(path)

    assert actual.sample_name == "demo"
    assert actual.file_ready_timeout_seconds == 1.5
    assert not hasattr(actual, "analysis_mode")
    assert not hasattr(actual, "output_dir")


def test_online_reducer_uses_offline_integration_code() -> None:
    src = ensure_v6_importable()

    assert (src / "aswaxs_live" / "reduction" / "aswaxs_sequence.py").is_file()


def test_old_settings_file_with_removed_keys_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"sample_name": "old", "num_frames": 3, "settle_seconds": 0.2}', encoding="utf-8")

    actual = OnlineConfig.load(path)

    assert actual.sample_name == "old"
    assert actual.file_ready_timeout_seconds == 2.0


def test_online_reducer_gui_does_not_embed_legacy_viewer() -> None:
    import inspect

    from aswaxs_live.tools.online_reducer.app import MainWindow

    build_ui_source = inspect.getsource(MainWindow._build_ui)

    assert "Open V6 curve viewer" not in build_ui_source
    assert "viewer_button" not in build_ui_source


def _curve_payload(frame: int, *, detector: str = "Pil300K", group: int = 3) -> dict[str, object]:
    q = np.linspace(0.01, 0.2, 20)
    return {
        "detector": detector,
        "sequence_index": frame,
        "energy_index": 1,
        "group_index": group,
        "frame_index": frame,
        "energy_kev": 12.0,
        "monitor_value": 100.0,
        "source_path": f"frame_{frame:03d}.h5",
        "q": q,
        "intensity": 1.0 / q + frame * 0.001,
        "sigma": np.full(q.size, 0.01),
    }


def test_online_curve_store_builds_qc_series_without_raw_file_reads() -> None:
    store = OnlineCurveStore()
    first = store.add_payload(_curve_payload(1))
    second = store.add_payload(_curve_payload(2))

    label, series = store.frame_series([0, 1])

    assert first.q is second.q
    assert "Pil300K" in label
    assert series.intensity.shape == (2, 20)
    assert series.source_path == ["frame_001.h5", "frame_002.h5"]


def test_online_curve_store_rejects_mixed_qc_series() -> None:
    store = OnlineCurveStore()
    store.add_payload(_curve_payload(1))
    store.add_payload(_curve_payload(2, detector="Eig1M"))

    try:
        store.frame_series([0, 1])
    except ValueError as exc:
        assert "same detector" in str(exc)
    else:
        raise AssertionError("mixed detector curves were accepted for frame QC")


