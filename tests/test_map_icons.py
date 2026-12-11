from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_icons import MapIconsDetector, MapIconsResult
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
W1 = ROOT / "frames" / "wl_w1_map_pan_whisper" / "frames"
CITY = ROOT / "frames" / "wl_w1c_city_card" / "frames"
FIGHT = ROOT / "frames" / "wl_w1d_fight_icon" / "frames"


def settings() -> dict:
    return yaml.safe_load((CONFIG / "detectors" / "map_icons.yaml").read_text(encoding="utf-8"))


def detector(config: dict | None = None) -> MapIconsDetector:
    return MapIconsDetector(config if config is not None else settings(), load_rois(CONFIG / "rois.yaml"), ROOT)


def recorded(folder: Path, number: int) -> np.ndarray:
    path = folder / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def measure(image: np.ndarray, config: dict | None = None) -> MapIconsResult:
    result = detector(config).update(StampedFrame(0, 0, image))
    assert result is not None
    return result


def paste(image: np.ndarray, kind: str, state: str, x: int, y: int) -> None:
    template = cv2.imread(str(ROOT / settings()[kind][state]["template"]), cv2.IMREAD_UNCHANGED)
    h, w = template.shape[:2]
    area = image[y:y + h, x:x + w]
    mask = template[:, :, 3] != 0
    area[mask] = template[:, :, :3][mask]


def find(result: MapIconsResult, kind: str, state: str, x: int, y: int, slack: int = 5):
    return [c for c in result.candidates if c.kind == kind and c.state == state
            and abs(c.cx - x) <= slack and abs(c.cy - y) <= slack]


@pytest.mark.parametrize(("folder", "number", "kind", "state", "x", "y"), [
    (W1, 7373, "waypoint", "selected", 918, 540),
    (W1, 7373, "waypoint", "plain", 722, 604),
    (W1, 7373, "waypoint", "plain", 1146, 733),
    (W1, 7373, "waypoint", "plain", 1326, 495),
    (W1, 3100, "city", "plain", 607, 419),
    (CITY, 96, "city", "plain", 947, 409),
    (CITY, 193, "city", "plain", 947, 409),
    (CITY, 290, "city", "plain", 947, 409),
    (CITY, 387, "city", "selected", 920, 543),
    (CITY, 774, "city", "selected", 920, 543),
    (CITY, 96, "waypoint", "plain", 467, 638),
    (FIGHT, 299, "whisper_fight", "plain", 1009, 631),
    (FIGHT, 748, "whisper_fight", "plain", 983, 605),
    (FIGHT, 1496, "whisper_fight", "plain", 1032, 637),
    (FIGHT, 2094, "whisper_fight", "plain", 821, 544),
    (FIGHT, 2244, "whisper_fight", "plain", 821, 544),
    (FIGHT, 1047, "whisper_fight", "selected", 923, 543),
    (FIGHT, 1199, "whisper_fight", "selected", 923, 543),
    (FIGHT, 1944, "whisper_fight", "selected", 921, 543),
    (FIGHT, 2393, "whisper_fight", "selected", 907, 544),
    (FIGHT, 2452, "whisper_fight", "selected", 920, 544),
    (FIGHT, 2543, "whisper_fight", "selected", 920, 544),
    (FIGHT, 2692, "whisper_fight", "selected", 919, 541),
    (FIGHT, 2992, "whisper_fight", "selected", 919, 541),
])
def test_recorded_kind_and_state(folder: Path, number: int, kind: str, state: str, x: int, y: int) -> None:
    matches = find(measure(recorded(folder, number)), kind, state, x, y)
    assert len(matches) == 1


@pytest.mark.parametrize(("kind", "state"), [
    ("waypoint", "plain"), ("waypoint", "selected"), ("city", "plain"), ("city", "selected"),
    ("whisper_fight", "plain"), ("whisper_fight", "selected"),
])
@pytest.mark.parametrize(("x", "y", "occluded"), [(900, 520, False), (150, 170, True), (1200, 700, False)])
def test_pasted_icon_and_hud_mask(kind: str, state: str, x: int, y: int, occluded: bool) -> None:
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, kind, state, x, y)
    _, _, w, h = settings()[kind][state]["crop"]
    matches = find(measure(image), kind, state, x + w // 2, y + h // 2, 1)
    assert len(matches) == 1 and matches[0].occluded == occluded


@pytest.mark.parametrize(("x", "y"), [
    (100, 10), (600, 80), (900, 150), (150, 170),
    (100, 800), (600, 980), (800, 1030), (1830, 500),
])
def test_each_hud_rectangle_marks_candidate(x: int, y: int) -> None:
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, "city", "plain", x, y)
    matches = find(measure(image), "city", "plain", x + 14, y + 15, 1)
    assert len(matches) == 1 and matches[0].occluded


def test_two_icons_twenty_pixels_apart() -> None:
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, "waypoint", "plain", 900, 520)
    paste(image, "waypoint", "plain", 920, 520)
    result = measure(image)
    assert find(result, "waypoint", "plain", 913, 533, 2)
    assert find(result, "waypoint", "plain", 933, 533, 2)


def test_plain_icon_at_reticle_remains_plain() -> None:
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, "city", "plain", 904, 525)
    matches = find(measure(image), "city", "plain", 918, 540, 1)
    assert len(matches) == 1


def test_deduplicates_competing_states_at_same_location() -> None:
    config = settings()
    config["city"]["selected"] = deepcopy(config["city"]["plain"])
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, "city", "plain", 900, 520)
    result = measure(image, config)
    assert len(result.candidates) == 1
    assert (result.candidates[0].kind, result.candidates[0].state) == ("city", "plain")


def test_invalid_frame_dimensions() -> None:
    with pytest.raises(ValueError, match="frame_size"):
        measure(np.zeros((100, 100, 3), np.uint8))


def test_no_icons_returns_empty() -> None:
    assert measure(np.zeros((1080, 1920, 3), np.uint8)).candidates == ()


@pytest.mark.parametrize(("kind", "state", "folder", "number"), [
    ("waypoint", "plain", W1, 7373), ("waypoint", "selected", W1, 7373),
    ("city", "plain", CITY, 96), ("city", "selected", CITY, 387),
    ("whisper_fight", "plain", FIGHT, 299), ("whisper_fight", "selected", FIGHT, 1047),
])
def test_template_is_masked_recording_crop(kind: str, state: str, folder: Path, number: int) -> None:
    spec = settings()[kind][state]
    template = cv2.imread(str(ROOT / spec["template"]), cv2.IMREAD_UNCHANGED)
    x, y, w, h = spec["crop"]
    assert np.array_equal(template[:, :, :3], recorded(folder, number)[y:y + h, x:x + w])
    assert np.count_nonzero(template[:, :, 3]) > 0
    assert np.count_nonzero(template[:, :, 3] == 0) > 0


def test_card_occlusion_and_hud_occlusion_preserved() -> None:
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, "city", "plain", 900, 520)
    paste(image, "city", "plain", 150, 170)
    d = detector()
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None
    marked = d.with_card(result, (890, 500, 60, 60))
    assert len(marked.candidates) == 2 and all(c.occluded for c in marked.candidates)
    assert any(not c.occluded for c in result.candidates)


def test_sorted_distance_and_cap() -> None:
    config = settings()
    config["max_candidates"] = 2
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    for x in (100, 800, 900):
        paste(image, "city", "plain", x, 500)
    result = measure(image, config)
    assert len(result.candidates) == 2
    distances = [(c.cx - 918) ** 2 + (c.cy - 540) ** 2 for c in result.candidates]
    assert distances == sorted(distances)
    assert all(c.cx > 800 for c in result.candidates)


@pytest.mark.parametrize(("kind", "state", "field", "value"), [
    ("waypoint", "plain", "template", "missing.png"),
    ("waypoint", "selected", "crop", [0, 0, 0, 2]),
    ("city", "plain", "crop", [1910, 100, 28, 30]),
    ("city", "plain", "threshold", float("nan")),
    ("city", "selected", "template", None),
    ("whisper_fight", "plain", "template", "missing.png"),
    ("whisper_fight", "selected", "threshold", 1.1),
])
def test_invalid_template_config(kind: str, state: str, field: str, value: object) -> None:
    config = deepcopy(settings())
    config[kind][state][field] = value
    with pytest.raises(ValueError):
        detector(config)


@pytest.mark.parametrize(("key", "value"), [
    ("hud_rois", ["missing"]), ("hud_rois", []), ("frame_size", [1920, 0]),
    ("reticle_center", [1920, 0]), ("max_candidates", 0), ("cadence", 0), ("merge_distance", 0),
    ("cyan", {"hue_range": [180, 0]}),
])
def test_invalid_root_config(key: str, value: object) -> None:
    config = settings()
    config[key] = value
    with pytest.raises(ValueError):
        detector(config)


@pytest.mark.parametrize("number", [3957, 6594])
def test_other_whisper_is_not_fight_at_reticle(number: int) -> None:
    result = measure(recorded(W1, number))
    assert not any(c.kind == "whisper_fight" and (c.cx - 918) ** 2 + (c.cy - 540) ** 2 < 40 ** 2
                   for c in result.candidates)


@pytest.mark.slow
def test_recorded_overlapping_fight_excludes_other_whispers() -> None:
    result = measure(recorded(ROOT / "frames" / "wl5_l0_01" / "frames", 598))
    fights = [c for c in result.candidates if c.kind == "whisper_fight"]
    matches = [c for c in fights if c.state == "plain" and (c.cx - 662) ** 2 + (c.cy - 515) ** 2 <= 8 ** 2]
    assert len(matches) == 1
    for x, y in [(515, 489), (818, 625), (636, 575), (596, 416), (779, 638)]:
        assert not any((c.cx - x) ** 2 + (c.cy - y) ** 2 <= 20 ** 2 for c in fights)


def test_red_overlap_detected_but_sword_skull_distractor_rejected() -> None:
    image = np.random.default_rng(42).integers(100, 150, (1080, 1920, 3), dtype=np.uint8)
    paste(image, "whisper_fight", "plain", 900, 520)
    blob = np.zeros((28, 28), dtype=np.uint8)
    cv2.circle(blob, (27, 14), 12, 255, -1)
    assert 0.29 < np.count_nonzero(blob) / blob.size < 0.31
    patch = image[520:548, 900:928]
    patch[blob != 0] = (30, 30, 180)
    d = detector()
    icon = next(i for i in d.icons if i.kind == "whisper_fight" and i.state == "plain")
    score = float(cv2.matchTemplate(patch, icon.pixels, cv2.TM_CCOEFF_NORMED, mask=icon.mask)[0, 0])
    assert 0.55 < score < 0.80

    distractor = image[520:548, 1200:1228]
    pink = (180, 100, 220)
    cv2.rectangle(distractor, (2, 2), (25, 25), pink, 2)
    cv2.line(distractor, (5, 23), (22, 6), pink, 2)
    cv2.line(distractor, (5, 6), (22, 23), pink, 2)
    cv2.circle(distractor, (14, 12), 6, pink, -1)
    cv2.rectangle(distractor, (11, 16), (17, 21), pink, -1)
    cv2.circle(distractor, (11, 12), 2, (35, 35, 35), -1)
    cv2.circle(distractor, (17, 12), 2, (35, 35, 35), -1)

    result = d.update(StampedFrame(0, 0, image))
    assert result is not None
    matches = find(result, "whisper_fight", "plain", 914, 534, 1)
    assert len(matches) == 1
    assert matches[0].score == pytest.approx(score)
    assert not any(c.kind == "whisper_fight" and (c.cx - 1214) ** 2 + (c.cy - 534) ** 2 <= 20 ** 2
                   for c in result.candidates)


def test_fight_proposal_threshold_validation() -> None:
    config = settings()
    config["whisper_fight"]["proposal_threshold"] = 1.1
    with pytest.raises(ValueError):
        detector(config)


def test_fight_card_occlusion() -> None:
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    paste(image, "whisper_fight", "plain", 900, 520)
    d = detector()
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None
    marked = d.with_card(result, (890, 500, 60, 60))
    assert find(marked, "whisper_fight", "plain", 914, 534, 1)[0].occluded


def test_factory_cadence_and_state_occlusion() -> None:
    detectors = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["map_icons"])

    class Screen:
        last_inference_frame_id = 0
        mounted_evidence: tuple[str, ...] = ()
        mode = "MAP"

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            return ScreenModeResult(self.mode, self.mode, ())

    class Hover:
        def update(self, frame: StampedFrame) -> MapHoverResult:
            return MapHoverResult(True, 1, "whisper", (890, 500, 60, 60), 1, 0, 1, 1100, False,
                                  None, None, None, frame.frame_id - frame.frame_id % 3)

    screen = Screen()
    updater = GameStateUpdater({"screen_mode": screen, "map_hover": Hover(), **detectors},
                               load_health_config(CONFIG, "s09"))
    image = np.full((1080, 1920, 3), 140, np.uint8)
    paste(image, "city", "plain", 900, 520)
    state = updater.update(StampedFrame(0, 0, image))
    assert state.map_icons is not None and state.map_icons_frame_id == 0
    assert any(c.kind == "city" and c.occluded for c in state.map_icons.candidates)
    cached = updater.update(StampedFrame(1, 0, image))
    assert cached.map_icons == state.map_icons and cached.map_icons_frame_id == 0
    screen.mode = "IN_WORLD"
    assert updater.update(StampedFrame(2, 0, image)).map_icons is None


def test_state_does_not_apply_stale_card_to_new_icon_frame() -> None:
    class Screen:
        last_inference_frame_id = 0
        mounted_evidence: tuple[str, ...] = ()

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            return ScreenModeResult("MAP", "MAP", ())

    class Hover:
        def update(self, frame: StampedFrame) -> MapHoverResult:
            return MapHoverResult(True, 1, "whisper", (890, 500, 60, 60), 1, 0, 1, 1100, False,
                                  None, None, None, 0)

    updater = GameStateUpdater({"screen_mode": Screen(), "map_hover": Hover(), "map_icons": detector()},
                               load_health_config(CONFIG, "s09"))
    image = np.full((1080, 1920, 3), 140, np.uint8)
    paste(image, "city", "plain", 900, 520)
    assert updater.update(StampedFrame(0, 0, image)).map_icons is not None
    state = updater.update(StampedFrame(3, 0, image))
    assert state.map_icons is None and state.map_icons_frame_id is None
