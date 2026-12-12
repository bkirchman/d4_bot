from pathlib import Path

import cv2
import pytest

from d4_bot.detectors import build_detectors, load_rois
from framework.interfaces import StampedFrame

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("folder", "number", "expected"), [
    ("turnin_walk_16", 1032, True),
    ("turnin_walk_17", 1014, True),
    ("loop_06", 2941, False),
])
def test_recorded_interact_prompt(folder, number, expected):
    path = ROOT / "frames" / folder / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    detector = build_detectors(ROOT / "configs" / "detectors", load_rois(ROOT / "configs" / "rois.yaml"),
                               {}, include=("interact_prompt",))["interact_prompt"]
    result = detector.update(StampedFrame(0, 0, cv2.imread(str(path))))
    assert result is not None and result.present is expected
