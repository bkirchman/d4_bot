from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
import pytest

from d4_bot.detectors.map_pan import measure_scale


ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=256)
def recorded(number: int) -> np.ndarray:
    path = ROOT / "frames" / "wl_w1_map_pan_whisper" / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame unavailable: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    return image[180:680, 520:1480]


def mask() -> np.ndarray:
    result = np.ones((500, 960), dtype=np.uint8)
    result[310:410, 348:448] = 0
    result[:10, 300:580] = 0
    return result


@pytest.mark.parametrize("ratio", [1.2, 1.3, 1.5])
def test_scale_known_warp(ratio: float) -> None:
    before = recorded(3085)
    after = cv2.warpAffine(before, cv2.getRotationMatrix2D((480, 250), 0, ratio), (960, 500))
    actual, inliers, valid = measure_scale(before, after, mask())
    print("scale warp", ratio, actual, inliers, valid)
    assert valid and actual == pytest.approx(ratio, rel=0.03)


@lru_cache(maxsize=None)
def verify_plateau(first: int, last: int) -> None:
    for frame_id in range(first + 1, last + 1):
        ratio, _, valid = measure_scale(recorded(frame_id - 1), recorded(frame_id), mask())
        assert valid and abs(ratio - 1) <= 0.02, (frame_id, ratio, valid)


@pytest.mark.slow
@pytest.mark.parametrize(("before", "after", "first", "last"), [
    ((759, 773), (783, 806), 773, 806),
    ((783, 806), (814, 832), 806, 832),
    ((814, 832), (839, 900), 832, 900),
    ((960, 980), (994, 1090), 970, 1090),
], ids=[
    "f759-773_to_f783-806",
    "f783-806_to_f814-832",
    "f814-832_to_f839-900",
    "f960-980_to_f994-1090",
])
def test_scale_real_zoom(
    before: tuple[int, int], after: tuple[int, int], first: int, last: int,
) -> None:
    # Recording-only short windows were approved: intermediate levels last
    # fewer than 30 frames. These transitions are not assumed to be single taps.
    verify_plateau(*before)
    verify_plateau(*after)
    ratio, inliers, valid = measure_scale(recorded(first), recorded(last), mask())
    reverse, reverse_inliers, reverse_valid = measure_scale(recorded(last), recorded(first), mask())
    print("W1 plateaus", before, "to", after, "frames", first, last,
          "ratios", ratio, reverse, "inliers", inliers, reverse_inliers)
    assert valid and reverse_valid
    assert ratio * reverse == pytest.approx(1, rel=0.03)
    assert 0.25 < ratio < 4 and 0.25 < reverse < 4
    assert abs(ratio - 1) > 0.04


def test_scale_settled_noop() -> None:
    ratio, _, valid = measure_scale(recorded(1440), recorded(1441), mask())
    assert valid and ratio == pytest.approx(1, abs=0.02)


def test_scale_card_appearance_masked() -> None:
    before = recorded(3085)
    after = cv2.warpAffine(before, cv2.getRotationMatrix2D((480, 250), 0, 1.3), (960, 500))
    after[50:350, 540:900] = recorded(1799)[50:350, 540:900]
    exclusion = mask()
    exclusion[50:350, 540:900] = 0
    ratio, _, valid = measure_scale(before, after, exclusion)
    assert valid and ratio == pytest.approx(1.3, rel=0.03)


def test_scale_textureless_and_invalid_shapes() -> None:
    gray = np.zeros((500, 960), dtype=np.uint8)
    ratio, inliers, valid = measure_scale(gray, gray, mask())
    assert ratio == 1 and inliers == 0 and not valid
    with pytest.raises(ValueError, match="matching uint8"):
        measure_scale(gray, gray[:, :100], mask())
