from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.cadence import CadencedDetector
from framework.interfaces import StampedFrame
from test_screen_mode import _image


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def _detector() -> CadencedDetector[bool]:
    result = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["skill_bar_color"])
    detector = result["skill_bar_color"]
    assert isinstance(detector, CadencedDetector)
    return detector


@pytest.mark.parametrize("pixels,expected", [(0, False), (3847, False), (3848, True), (19240, True)])
def test_saturation_pixel_threshold(pixels: int, expected: bool) -> None:
    image = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    indices = np.arange(pixels)
    image[982 + indices // 370, 355 + indices % 370] = (0, 0, 255)
    assert _detector().update(StampedFrame(0, 0, image)) is expected


def test_cadence_uses_cached_result_and_frame_id() -> None:
    detector = _detector()
    grey = np.zeros((1080, 1920, 3), dtype=np.uint8)
    red = grey.copy()
    red[982:1034, 355:725] = (0, 0, 255)
    assert detector.update(StampedFrame(1, 0, grey)) is None
    assert detector.update(StampedFrame(2, 0, red)) is True
    assert detector.update(StampedFrame(3, 0, grey)) is True
    assert detector.last_inference_frame_id == 2
    assert detector.update(StampedFrame(4, 0, grey)) is False
    assert detector.last_inference_frame_id == 4


def test_default_cadence_is_one(tmp_path: Path) -> None:
    (tmp_path / "test.yaml").write_text(
        "type: color_match\nhue_range: [0, 179]\nsaturation_min: 81\nvalue_min: 0\npixel_threshold: 1\n",
        encoding="utf-8",
    )
    detector = build_detectors(tmp_path, {}, {})["test"]
    assert isinstance(detector, CadencedDetector)
    assert detector.update(StampedFrame(1, 0, np.zeros((1, 1, 3), dtype=np.uint8))) is False
    assert detector.last_inference_frame_id == 1


@pytest.mark.parametrize("relative,expected", [
    ("town_idle", False), ("combat_spot_hud", True),
])
def test_census_skill_bar(relative: str, expected: bool) -> None:
    folder = ROOT / "frames" / "census" / relative / "frames"
    path = folder / "frame_00000006.jpg" if relative == "town_idle" else next(iter(sorted(folder.glob("*.jpg"))), None)
    if path is None or not path.exists():
        pytest.skip("census frame not available")
    image = cv2.imread(str(path))
    assert image is not None
    assert _detector().update(StampedFrame(0, 0, image)) is expected


def test_screen_mode_template_evidence_still_classifies() -> None:
    detector = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["screen_mode"])["screen_mode"]
    image = _image("map_tab")
    first = detector.update(StampedFrame(0, 0, image))
    second = detector.update(StampedFrame(2, 0, image))
    assert first is not None and first.raw_mode == "MAP" and first.mode == "UNKNOWN"
    assert second is not None and second.raw_mode == second.mode == "MAP"


def test_boolean_registry_reads_color_and_contiguous_segment_bar(tmp_path: Path) -> None:
    for name in ("skill_bar_color.yaml", "grim_favors.yaml"):
        (tmp_path / name).write_text((CONFIG / "detectors" / name).read_text(), encoding="utf-8")
    registry = build_detector_registry(tmp_path, load_rois(CONFIG / "rois.yaml"), {})
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    color = registry.get("skill_bar_color")
    favors = registry.get("grim_favors")
    assert color(image) is False and favors(image) is False
    image[982:1034, 355:725] = (0, 0, 255)
    assert color(image) is True and favors(image) is False
    x, y, width = 1063, 990, 257
    image[y:y + 12, x:x + width // 10] = (0, 0, 255)
    assert favors(image) is True
    image[y:y + 12, x:x + width // 10] = 0
    image[y:y + 12, x + width // 10:x + 2 * width // 10] = (0, 0, 255)
    assert favors(image) is False
