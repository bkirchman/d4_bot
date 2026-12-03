from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from framework.interfaces import StampedFrame
from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.bar_fill import BarFillDetector, BarFillResult
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater


ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "hue_range": [172, 10], "saturation_min": 120, "value_min": 70,
    "column_red_fraction": 0.5, "min_fill_px": 20, "cadence": 2,
}


def image(left: int, width: int, hue: int = 0, rows: int = 12) -> np.ndarray:
    hsv = np.zeros((12, 340, 3), dtype=np.uint8)
    hsv[:rows, left:left + width] = (hue, 255, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize(
    ("left", "width", "hue", "rows", "expected"),
    [(11, 318, 0, 12, BarFillResult(True, 318, 11, 328)),
     (11, 159, 0, 12, BarFillResult(True, 159, 11, 169)),
     (0, 0, 0, 12, BarFillResult(False, None, None, None)),
     (40, 100, 0, 12, BarFillResult(True, 100, 40, 139)),
     (11, 318, 60, 12, BarFillResult(False, None, None, None)),
     (11, 318, 175, 12, BarFillResult(True, 318, 11, 328)),
     (11, 318, 3, 12, BarFillResult(True, 318, 11, 328)),
     (11, 19, 0, 12, BarFillResult(False, None, None, None)),
     (11, 20, 0, 6, BarFillResult(False, None, None, None)),
     (11, 20, 0, 7, BarFillResult(True, 20, 11, 30))],
)
def test_synthetic_bars(left: int, width: int, hue: int, rows: int, expected: BarFillResult) -> None:
    detector = BarFillDetector((0, 0, 340, 12), CONFIG)
    assert detector.update(StampedFrame(0, 0.0, image(left, width, hue, rows))) == expected


@pytest.mark.parametrize(
    ("key", "value"),
    [("hue_range", [180, 0]), ("hue_range", [True, 0]), ("hue_range", [0]),
     ("saturation_min", -1), ("saturation_min", 256), ("value_min", True),
     ("value_min", 256), ("column_red_fraction", -0.1), ("column_red_fraction", 1.1),
     ("column_red_fraction", float("nan")), ("column_red_fraction", True),
     ("min_fill_px", 0), ("min_fill_px", 341), ("min_fill_px", 1.0), ("cadence", 0),
     ("cadence", True)],
)
def test_invalid_config(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        BarFillDetector((0, 0, 340, 12), {**CONFIG, key: value})


def test_cadence_registry_and_state_wiring() -> None:
    rois = load_rois(ROOT / "configs" / "rois.yaml")
    detector = build_detectors(ROOT / "configs" / "detectors", rois, {}, include=["target_bar_fill"])["target_bar_fill"]
    updater = GameStateUpdater({"target_bar_fill": detector}, load_health_config(ROOT / "configs", "s09"))
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[44:56, 790:1130] = image(11, 318)
    assert updater.update(StampedFrame(1, 0, frame)).target_bar_fill_frame_id is None
    state = updater.update(StampedFrame(2, 1, frame))
    assert (state.target_bar_fill_px, state.target_bar_fill_frame_id) == (318, 2)
    state = updater.update(StampedFrame(3, 2, np.zeros_like(frame)))
    assert (state.target_bar_fill_px, state.target_bar_fill_frame_id) == (318, 2)
    state = updater.update(StampedFrame(4, 3, np.zeros_like(frame)))
    assert (state.target_bar_fill_px, state.target_bar_fill_frame_id) == (None, 4)
    state = GameStateUpdater({}, load_health_config(ROOT / "configs", "s09")).update(StampedFrame(4, 3, frame))
    assert (state.target_bar_fill_px, state.target_bar_fill_frame_id) == (None, None)


def test_invalid_roi_rejected() -> None:
    detector = BarFillDetector((0, 0, 340, 12), CONFIG)
    with pytest.raises(ValueError, match="ROI"):
        detector.update(StampedFrame(0, 0, np.zeros((10, 340, 3), dtype=np.uint8)))


def test_gaps_do_not_reduce_span() -> None:
    frame = image(11, 318)
    frame[:, 100:120] = 0
    result = BarFillDetector((0, 0, 340, 12), CONFIG).update(StampedFrame(0, 0, frame))
    assert result == BarFillResult(True, 318, 11, 328)


def test_real_frames() -> None:
    paths = [
        ROOT / "frames" / run / "frames" / f"frame_{number:08}.jpg"
        for run, number in [("travel_run_01", 270), ("travel_run_01", 1410),
                            ("travel_run_01", 1470), ("combat_run_18", 211), ("combat_run_18", 271)]
    ]
    if not all(path.exists() for path in paths):
        pytest.skip("requested recorded frames not available")
    detector = BarFillDetector((790, 44, 340, 12), CONFIG)
    results = [detector.update(StampedFrame(2 * i, i, cv2.imread(str(path)))) for i, path in enumerate(paths)]
    assert all(result is not None for result in results)
    full1, full2, absent, before, after = results
    assert full1 is not None and full2 is not None and full1.fill_px is not None and full2.fill_px is not None
    assert full1.fill_px >= 310 and full2.fill_px >= 310 and abs(full1.fill_px - full2.fill_px) <= 4
    assert absent is not None and not absent.present
    assert before is not None and after is not None and before.fill_px is not None and after.fill_px is not None
    assert before.fill_px > after.fill_px + 100
