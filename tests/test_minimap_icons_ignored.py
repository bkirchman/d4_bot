"""The rift and red sword map icons are not enemies; recorded frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import load_rois
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector
from d4_bot.detectors.rift_icon import find_rift_icons, in_rift_box, load_rift_icon_settings


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "detectors" / "minimap_enemy_dots.yaml").read_text())
ROI = tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"])
ORANGE, RED = CONFIG["bands"]
SETTINGS = load_rift_icon_settings(ORANGE["rift_icon"])
DETECTOR = MinimapEnemyDotsDetector(ROI, CONFIG)
BEFORE = MinimapEnemyDotsDetector(ROI, {**CONFIG, "bands": [
    {key: value for key, value in band.items() if key not in ("rift_icon", "ignore_icons")}
    for band in CONFIG["bands"]]})


@pytest.fixture(params=[False, True], ids=["recorded", "sharpened"])
def sharpen(request):
    def apply(image):
        if not request.param:
            return image
        return cv2.addWeighted(image, 1.5, cv2.GaussianBlur(image, (0, 0), 1.2), -0.5, 0)
    return apply


def _read(path: Path) -> np.ndarray:
    if not path.exists():
        pytest.skip(f"recorded frame not present: {path}")
    return cv2.imread(str(path))


def _frame(run: str, number: int) -> np.ndarray:
    return _read(ROOT / "frames" / run / "frames" / f"frame_{number:08d}.jpg")


def _rifts(image: np.ndarray):
    x, y, width, height = ROI
    return find_rift_icons(cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV), SETTINGS)


def test_active_rift_has_no_orange_dots(sharpen) -> None:
    paths = sorted((ROOT / "frames" / "rift_icon_01" / "frames").glob("frame_*.jpg"))[::20]
    if not paths:
        pytest.skip("recording not present: rift_icon_01")
    removed = 0
    for path in paths:
        image = sharpen(cv2.imread(str(path)))
        active = [rift for rift in _rifts(image) if rift.active]
        result = DETECTOR.detect(image)
        assert active, path.name
        assert not [dot for dot in result.dots if dot.band == "orange"
                    and any(in_rift_box(dot.dx, dot.dy, rift, SETTINGS) for rift in active)], path.name
        removed += result.rift_ignored
    assert removed >= 3 * len(paths)


@pytest.mark.parametrize("run,number", [
    ("helltide_run_05", 2640), ("helltide_run_05", 11500), ("helltide_run_01", 420),
    ("loop_09", 13150), ("loop_09", 15400),
])
def test_inactive_rift_keeps_its_enemies(run, number, sharpen) -> None:
    image = sharpen(_frame(run, number))
    assert [rift.active for rift in _rifts(image)] == [False]
    assert DETECTOR.detect(image).dots == BEFORE.detect(image).dots


@pytest.mark.parametrize("run", ["helltide_run_02", "helltide_run_04"])
def test_no_rift_leaves_dots_unchanged(run, sharpen) -> None:
    for number in (1000, 4492, 7857, 12355):
        image = sharpen(_frame(run, number))
        assert not _rifts(image), number
        assert DETECTOR.detect(image).dots == BEFORE.detect(image).dots, number


@pytest.mark.parametrize("number", [12779, 13232, 16241, 16716, 17296, 17715])
def test_sword_icon_leaves_no_red_dots(number, sharpen) -> None:
    image = sharpen(_read(ROOT / "frames" / "helltide_run_07" / "stuck" / f"stall_{number:08d}.jpg"))
    x, y, width, height = ROI
    icon, = (item for item in DETECTOR.bands if item.ignore_icons)
    found = icon.ignore_icons[0].centres(image[y:y + height, x:x + width])
    assert len(found)
    across, down = RED["ignore_icons"][0]["box"]
    on_icon = [dot for dot in BEFORE.detect(image).dots if dot.band == "red" and np.any(
        (np.abs(found[:, 0] - width / 2 - dot.dx) <= across) & (np.abs(found[:, 1] - height / 2 - dot.dy) <= down))]
    result = DETECTOR.detect(image)
    assert on_icon and result.icons_ignored >= len(on_icon)
    assert not set(on_icon) & set(result.dots)
    assert [d for d in result.dots if d.band == "orange"] == [d for d in BEFORE.detect(image).dots
                                                             if d.band == "orange"]


@pytest.mark.parametrize("run,numbers", [
    ("red_area_01", (6, 306, 600)), ("combat_run_17", (100, 600, 900)), ("clear_run_09", (300, 700, 1100)),
])
def test_sword_filter_keeps_other_red_dots(run, numbers, sharpen) -> None:
    for number in numbers:
        image = sharpen(_frame(run, number))
        assert ([d for d in DETECTOR.detect(image).dots if d.band == "red"]
                == [d for d in BEFORE.detect(image).dots if d.band == "red"]), number
