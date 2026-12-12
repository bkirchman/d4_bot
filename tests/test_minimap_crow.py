from pathlib import Path

import cv2
import numpy as np
import pytest

from d4_bot.detectors import build_detectors, load_rois
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]


def detector():
    config = ROOT / "configs"
    return build_detectors(config / "detectors", load_rois(config / "rois.yaml"), {},
                           include=("minimap_crow",))["minimap_crow"]


def frame(name, number):
    path = ROOT / "frames" / name / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip("recording unavailable")
    image = cv2.imread(str(path))
    return StampedFrame(number, number / 60, image)


@pytest.mark.parametrize(("name", "samples"), [
    ("wl_w3_tree_turnin", [(900, -100, 15), (1140, -73, 4), (1200, -49, -17), (1330, -1, -1)]),
    ("loop_07", [(900, -104, 12), (1111, -83, 12), (1220, -58, -7), (1340, -37, -9)]),
])
def test_recorded_crow_tracks_reference(name, samples):
    crow = detector()
    start, end = samples[0][0], samples[-1][0]
    wanted = {number: (x, y) for number, x, y in samples}
    for i in range(start, end + 1):
        result = crow.update(frame(name, i))
        if i in wanted:
            assert result is not None
            x, y = wanted[i]
            assert abs(result.dx - x) < 2 and abs(result.dy - y) < 2
            assert result.frame_id == i


@pytest.mark.parametrize("name", ["turnin_walk_16", "turnin_walk_17"])
def test_non_purple_crow_is_not_acquired(name):
    crow = detector()
    for i in (660, 700, 750, 850, 900):
        assert crow.update(frame(name, i)) is None


def test_reset_reacquires_at_arrival():
    crow = detector()
    assert crow.update(frame("loop_07", 900)) is not None
    crow.reset()
    assert crow.update(frame("wl_w3_tree_turnin", 900)) is not None


def test_position_gate_ignores_a_better_distant_crow():
    crow = detector()
    image = frame("wl_w3_tree_turnin", 900).frame.copy()
    icon = image[151:190, 1631:1670].copy()
    image[90:129, 1770:1809] = icon
    image[155, 1635] = 0
    result = crow.update(StampedFrame(900, 0, image))
    assert result is not None and abs(result.dx + 100) < 2 and abs(result.dy - 15) < 2
