from __future__ import annotations

import numpy as np
import pytest

from aswaxs_live.tools.viewer.curves import (
    LEVEL_ANALYSIS,
    LEVEL_MONITOR,
    AverageError,
    BackgroundSlots,
    ViewCurve,
    average,
    kind_for_detector,
    level_note,
    subtract,
)

Q = np.linspace(0.01, 0.5, 50)


def _curve(label: str, kind: str = "SAXS", value: float = 1.0, sigma: float | None = 0.1, *,
           q: np.ndarray = Q, energy: float | None = 10.0, level: str = LEVEL_MONITOR) -> ViewCurve:
    return ViewCurve(
        label=label,
        q=q,
        intensity=np.full(q.size, value),
        sigma=None if sigma is None else np.full(q.size, sigma),
        kind=kind,
        level=level,
        energy_kev=energy,
    )


def test_kind_for_detector() -> None:
    assert kind_for_detector("Pil300K") == "SAXS"
    assert kind_for_detector("Eig1M") == "WAXS"


def test_slots_use_own_kind() -> None:
    slots = BackgroundSlots()
    saxs_bg, waxs_bg = _curve("water S", "SAXS"), _curve("water W", "WAXS")
    slots.set([saxs_bg, waxs_bg])
    assert slots.for_curve(_curve("s", "WAXS")) == (waxs_bg, "")
    assert slots.for_curve(_curve("s", "SAXS")) == (saxs_bg, "")


def test_slots_fall_back_to_single_slot_with_note() -> None:
    slots = BackgroundSlots()
    saxs_bg = _curve("water S", "SAXS")
    slots.set([saxs_bg])
    background, note = slots.for_curve(_curve("s", "WAXS"))
    assert background is saxs_bg
    assert "SAXS background" in note


def test_slots_two_filled_other_kind_none() -> None:
    slots = BackgroundSlots()
    slots.set([_curve("a", "SAXS"), _curve("b", "WAXS")])
    background, note = slots.for_curve(_curve("c", "Combined"))
    assert background is None
    assert "Combined" in note


def test_slots_clear_and_default_factor() -> None:
    slots = BackgroundSlots()
    assert slots.factor == pytest.approx(0.99)
    slots.set([_curve("a")])
    assert not slots.is_empty
    slots.clear()
    assert slots.is_empty
    assert slots.for_curve(_curve("x")) == (None, "")


def test_subtract_propagates_sigma() -> None:
    result = subtract(_curve("s", value=10.0, sigma=1.0), _curve("bg", value=4.0, sigma=2.0), 0.5)
    assert np.allclose(result.intensity, 8.0)
    assert np.allclose(result.sigma, np.sqrt(2.0))
    assert result.label == "s - 0.5 x bg"
    assert result.background_label == "bg"
    assert result.background_factor == 0.5
    assert result.inputs == ("s",)


def test_subtract_merges_levels() -> None:
    result = subtract(_curve("s"), _curve("bg", level=LEVEL_ANALYSIS), 1.0)
    assert result.level == "mixed"


def test_average_sigma_rule() -> None:
    curves = [_curve(f"f{i}", value=float(i), sigma=3.0) for i in range(1, 4)]
    (mean,) = average(curves)
    assert np.allclose(mean.intensity, 2.0)
    assert np.allclose(mean.sigma, np.sqrt(27.0) / 3.0)
    assert mean.inputs == ("f1", "f2", "f3")
    assert mean.label.startswith("avg of 3")


def test_average_refuses_energy() -> None:
    with pytest.raises(AverageError) as error:
        average([_curve("a", energy=10.000), _curve("b", energy=10.001)])
    assert "a" in str(error.value) and "b" in str(error.value)
    assert len(average([_curve("a", energy=10.0000), _curve("b", energy=10.0004)])) == 1


def test_average_refuses_no_overlap() -> None:
    with pytest.raises(AverageError):
        average([_curve("low", q=np.linspace(0.01, 0.1, 20)), _curve("high", q=np.linspace(0.2, 0.5, 20))])


def test_average_partial_overlap_uses_common_range() -> None:
    (mean,) = average([_curve("a", q=np.linspace(0.01, 0.3, 30)), _curve("b", q=np.linspace(0.1, 0.5, 30))])
    assert mean.q.min() >= 0.1 - 1e-12
    assert mean.q.max() <= 0.3 + 1e-12


def test_average_splits_by_kind() -> None:
    result = average([_curve("s1", "SAXS"), _curve("s2", "SAXS"), _curve("w1", "WAXS"), _curve("w2", "WAXS")])
    assert sorted(curve.kind for curve in result) == ["SAXS", "WAXS"]


def test_average_without_sigma() -> None:
    (mean,) = average([_curve("a", sigma=None), _curve("b", sigma=None)])
    assert mean.sigma is None


def test_level_note_mixed() -> None:
    assert level_note({LEVEL_MONITOR}) == ""
    assert "I/monitor" in level_note({LEVEL_MONITOR, LEVEL_ANALYSIS})


def test_average_of_kept_curves_keeps_their_background() -> None:
    bg = _curve("solvent", value=1.0)
    kept = [subtract(_curve(f"s{n}", value=3.0), bg, 0.99) for n in range(2)]
    (mean,) = average(kept)
    assert mean.background_label == "solvent" and mean.background_factor == pytest.approx(0.99)


def test_average_refuses_subtracted_with_unsubtracted() -> None:
    bg = _curve("solvent", value=1.0)
    with pytest.raises(AverageError, match="background"):
        average([subtract(_curve("s1", value=3.0), bg, 0.99), _curve("s2", value=3.0)])
    with pytest.raises(AverageError, match="background"):
        average([subtract(_curve("s1", value=3.0), bg, 0.99), subtract(_curve("s2", value=3.0), bg, 1.0)])
