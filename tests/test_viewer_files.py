from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import aswaxs_live.app.qt  # noqa: F401  - PySide6 first
import h5py
import numpy as np

from aswaxs_live.reduction.frame_curves import CalibrationFingerprint, FrameCurveWriter
from aswaxs_live.tools.viewer.curves import LEVEL_MIXED, ViewCurve
from aswaxs_live.tools.viewer.file_kind import (
    FILE_ANALYSIS,
    FILE_FRAMES_1D,
    FILE_PROCESSED,
    FILE_RAW,
    FILE_UNKNOWN,
    classify_h5,
)
from aswaxs_live.tools.viewer.processed_file import load_processed, save_processed
from test_asaxs_reference_curves import _combined
from test_online_history import _raw


def _frames_1d(tmp_path: Path) -> Path:
    raw = _raw(tmp_path, 1, 1, "Pil300K")
    poni = tmp_path / "x.poni"
    poni.write_text("dummy")
    mask = tmp_path / "m.npy"
    np.save(mask, np.zeros((4, 4)))
    fingerprint = CalibrationFingerprint.from_files(poni, mask, 10, "q_A^-1", "SPDS", "entry/data/data")
    writer = FrameCurveWriter(tmp_path / "plan_frames_1d.h5", fingerprint)
    q = np.linspace(0.01, 0.1, 10)
    writer.append(source_path=raw, source_size=raw.stat().st_size, raw_energy_kev=12.0, energy_kev=12.0,
                  monitor_value=1.0, q=q, intensity=np.ones(10), sigma=np.ones(10), image_shape=(32, 32))
    return writer.path


def test_classify_each_kind(tmp_path: Path) -> None:
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w") as handle:
        handle.create_group("nothing")
    processed = tmp_path / "p.h5"
    save_processed(processed, [ViewCurve("a", np.linspace(0.1, 1, 5), np.ones(5), None, "SAXS", "monitor")])
    assert classify_h5(_frames_1d(tmp_path))[0] == FILE_FRAMES_1D
    assert classify_h5(processed)[0] == FILE_PROCESSED
    assert classify_h5(_combined(tmp_path))[0] == FILE_ANALYSIS
    assert classify_h5(_raw(tmp_path, 2, 1, "Eig1M"))[0] == FILE_RAW
    kind, reason = classify_h5(empty)
    assert kind == FILE_UNKNOWN and reason


def test_classify_unreadable(tmp_path: Path) -> None:
    bad = tmp_path / "bad.h5"
    bad.write_text("not hdf5")
    kind, reason = classify_h5(bad)
    assert kind == FILE_UNKNOWN and "read" in reason.lower()


def test_processed_round_trip(tmp_path: Path) -> None:
    q = np.linspace(0.01, 0.5, 20)
    curves = [
        ViewCurve("avg of 2: a … b", q, np.arange(20.0), np.full(20, 0.1), "SAXS", "monitor", 12.0,
                  inputs=("a", "b")),
        ViewCurve("s - 0.99 x w", q, np.ones(20), None, "WAXS", LEVEL_MIXED, None, inputs=("s",),
                  background_label="w", background_factor=0.99, source_path="Y:/x.h5"),
    ]
    path = tmp_path / "processed.h5"
    save_processed(path, curves)
    loaded = load_processed(path)
    assert [curve.label for curve in loaded] == [curve.label for curve in curves]
    first, second = loaded
    assert np.allclose(first.intensity, curves[0].intensity) and np.allclose(first.sigma, 0.1)
    assert first.inputs == ("a", "b") and first.energy_kev == 12.0 and first.kind == "SAXS"
    assert second.sigma is None and second.energy_kev is None
    assert second.background_label == "w" and second.background_factor == 0.99
    assert second.level == LEVEL_MIXED and second.source_path == "Y:/x.h5"
    assert all(curve.origin == "processed" for curve in loaded)
