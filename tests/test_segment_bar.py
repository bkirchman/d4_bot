from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from framework.interfaces import StampedFrame
from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.segment_bar import SegmentBarDetector


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
ROI = (1063, 990, 257, 12)


def _detector() -> SegmentBarDetector:
    detector = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["grim_favors"])["grim_favors"]
    assert isinstance(detector, SegmentBarDetector)
    return detector


def _image(filled: set[int], hue: int = 0) -> np.ndarray:
    hsv = np.zeros((1080, 1920, 3), dtype=np.uint8)
    x, y, width, height = ROI
    for index in filled:
        hsv[y:y + height, x + index * width // 10:x + (index + 1) * width // 10] = (hue, 255, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize("count", [0, 5, 10])
def test_segment_counts_and_contiguity(count: int) -> None:
    result = _detector().update(StampedFrame(0, 0, _image(set(range(count)))))
    assert result is not None
    assert result.filled == count and result.contiguous
    assert result.fractions == (1.0,) * count + (0.0,) * (10 - count)
    assert result.frame_id == 0


def test_segment_gap_is_not_contiguous() -> None:
    result = _detector().update(StampedFrame(0, 0, _image({0, 1, 3})))
    assert result is not None and result.filled == 3 and not result.contiguous


@pytest.mark.parametrize("hue", [0, 10, 170, 179])
def test_hue_wrap(hue: int) -> None:
    result = _detector().update(StampedFrame(0, 0, _image(set(range(5)), hue)))
    assert result is not None and result.filled == 5 and result.contiguous


def test_builder_and_cadence_retain_detection_frame() -> None:
    detector = _detector()
    assert detector.update(StampedFrame(1, 0, _image(set()))) is None
    first = detector.update(StampedFrame(2, 0, _image(set(range(5)))))
    cached = detector.update(StampedFrame(3, 0, _image(set(range(10)))))
    latest = detector.update(StampedFrame(4, 0, _image(set(range(10)))))
    assert first == cached and first is not None and first.frame_id == 2 and first.filled == 5
    assert latest is not None and latest.frame_id == 4 and latest.filled == 10


@pytest.mark.parametrize("key,value", [
    ("segments", 0), ("segments", True), ("inset_px", -1), ("inset_px", 6),
    ("hue_range", [180, 0]), ("hue_range", [0]), ("saturation_min", 256),
    ("value_min", -1), ("segment_fill_threshold", float("nan")),
    ("segment_fill_threshold", 1.1), ("cadence", 0),
])
def test_invalid_detector_config_rejected(key: str, value: object) -> None:
    config = {
        "segments": 10, "inset_px": 3, "hue_range": [170, 10], "saturation_min": 120,
        "value_min": 90, "segment_fill_threshold": 0.5, "cadence": 2,
    }
    config[key] = value
    with pytest.raises(ValueError):
        SegmentBarDetector(ROI, config)


def test_census_map_frame() -> None:
    path = ROOT / "frames" / "census" / "map_open" / "frames" / "frame_00000060.jpg"
    if not path.exists():
        pytest.skip("census map frame not available")
    image = cv2.imread(str(path))
    assert image is not None
    result = _detector().update(StampedFrame(60, 1, image))
    assert result is not None and result.filled == 5 and result.contiguous
