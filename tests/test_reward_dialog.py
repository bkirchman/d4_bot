from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.reward_dialog import RewardDialogDetector, RewardDialogResult
from d4_bot.health import load_health_config
from d4_bot.state import GameState, GameStateUpdater
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
FRAMES = ROOT / "frames" / "wl_w3_tree_turnin" / "frames"


def detector() -> RewardDialogDetector:
    result = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["reward_dialog"])
    assert isinstance(result["reward_dialog"], RewardDialogDetector)
    return result["reward_dialog"]


def recorded(number: int) -> np.ndarray:
    path = FRAMES / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def synthetic() -> np.ndarray:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    for key in ("title", "footer"):
        x, y, w, h = config[key]["crop"]
        image[y:y + h, x:x + w] = cv2.imread(str(ROOT / config[key]["template"]))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    for index, (x, y, w, h) in enumerate(config["layouts"][0]["name_rois"]):
        if index == 0:
            hsv[y:y + h, x:x + w] = (0, 200, 120)
        hsv[y + 20:y + 30, x + 20:x + 120] = (20, 200, 220) if index % 2 == 0 else (0, 0, 220)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def measure(image: np.ndarray) -> RewardDialogResult:
    result = detector().update(StampedFrame(0, 0.0, image))
    assert result is not None
    return result


def recolor_names(image: np.ndarray, colors: tuple[int, int, int, int]) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    for (x, y, w, h), color in zip(config["layouts"][0]["name_rois"], colors):
        area = hsv[y:y + h, x:x + w]
        hue, saturation, value = cv2.split(area)
        orange = (hue >= 14) & (hue <= 26) & (saturation >= 120) & (value >= 150)
        gray = (saturation < 60) & (value >= 150)
        text = orange | gray
        area[text] = (0, 0, 220) if color == 0 else (color, 220, 220)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_recorded_dialog_and_non_dialog() -> None:
    assert measure(recorded(1700)) == RewardDialogResult(True, ("starred", "junk", "starred", "junk"), 0, 0)
    assert measure(recorded(2400)) == RewardDialogResult(False, (), None, 0)


def test_recorded_three_row_dialog() -> None:
    path = ROOT / "frames" / "turnin_walk_21" / "frames" / "frame_00001061.jpg"
    if not path.exists():
        pytest.skip("three-row recording unavailable")
    image = cv2.imread(str(path))
    result = measure(image)
    assert result.present and len(result.rows) == 3 and result.highlighted_row == 0


@pytest.mark.parametrize("title_layout", [0, 1])
def test_mixed_layout_title_and_footer_are_not_present(title_layout: int) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text())
    rois = load_rois(CONFIG / "rois.yaml")
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for key, index in (("title", title_layout), ("footer", 1 - title_layout)):
        base_roi = rois[config[key]["roi"]]
        target_roi = rois[config["layouts"][index][f"{key}_roi"]]
        x, y, w, h = config[key]["crop"]
        x += target_roi[0] - base_roi[0]
        y += target_roi[1] - base_roi[1]
        image[y:y + h, x:x + w] = cv2.imread(str(ROOT / config[key]["template"]))
    assert not measure(image).present


@pytest.mark.parametrize("change", ["duplicate", "mismatch", "missing_roi"])
def test_invalid_layout_configuration(change: str) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text())
    if change == "duplicate":
        config["layouts"][1] = deepcopy(config["layouts"][0])
    elif change == "mismatch":
        config["layouts"][1]["background_rois"] = deepcopy(config["layouts"][0]["background_rois"])
    else:
        config["layouts"][1]["title_roi"] = "missing"
    with pytest.raises(ValueError):
        RewardDialogDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


def test_templates_match_recorded_crops() -> None:
    image = recorded(1700)
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    for key in ("title", "footer"):
        x, y, w, h = config[key]["crop"]
        template = cv2.imread(str(ROOT / config[key]["template"]))
        assert np.array_equal(template, image[y:y + h, x:x + w])


def test_synthetic_dialog_and_hidden_template() -> None:
    image = synthetic()
    assert measure(image) == RewardDialogResult(True, ("starred", "junk", "starred", "junk"), 0, 0)
    image[280:312, 780:1140] = 0
    assert not measure(image).present


def test_both_templates_required() -> None:
    image = synthetic()
    image[760:815, 840:1110] = 0
    assert not measure(image).present


def test_recolored_recorded_names_and_all_junk() -> None:
    image = recorded(1700)
    result = measure(recolor_names(image, (0, 0, 0, 0)))
    assert result.rows == ("junk",) * 4
    result = measure(recolor_names(image, (0, 0, 60, 0)))
    assert result.rows == ("junk", "junk", "other", "junk")


def test_moved_highlight_on_recorded_frame() -> None:
    image = recorded(1700)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    for y, h, selected in ((338, 97, False), (545, 95, True)):
        area = hsv[y:y + h, 800:1130]
        hue, sat, value = cv2.split(area)
        red = ((hue <= 10) | (hue >= 170)) & (sat >= 100) & (value >= 50)
        if selected:
            area[value < 150] = (0, 200, 120)
        else:
            area[red] = (0, 0, 40)
    assert measure(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)).highlighted_row == 2


def test_highlight_unknown_when_no_row_is_red() -> None:
    image = synthetic()
    image[338:435, 800:1130] = 0
    assert measure(image).highlighted_row is None


@pytest.mark.parametrize(("key", "value"), [
    ("orange_hue_range", [180, 0]), ("orange_hue_range", [0]), ("red_hue_range", [True, 1]),
    ("orange_saturation_min", -1), ("orange_value_min", 256), ("gray_saturation_max", True),
    ("text_value_min", None), ("red_saturation_min", 256), ("red_value_min", -1),
    ("orange_fraction_min", 0), ("gray_fraction_min", -0.1), ("gray_text_fraction_min", 1.1),
    ("red_fraction_min", float("nan")), ("red_fraction_min", True), ("cadence", 0),
    ("name_rois", []), ("background_rois", [[0, 0, 0, 1]] * 4),
])
def test_invalid_config_rejected(key: str, value: object) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    if key in ("name_rois", "background_rois"):
        config["layouts"][0][key] = value
    else:
        config[key] = value
    with pytest.raises(ValueError, match=key):
        RewardDialogDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize("key", [
    "title", "footer", "layouts", "name_rois", "background_rois", "orange_hue_range", "orange_saturation_min",
    "orange_value_min", "orange_fraction_min", "gray_saturation_max", "text_value_min",
    "gray_fraction_min", "gray_text_fraction_min", "red_hue_range", "red_saturation_min",
    "red_value_min", "red_fraction_min", "cadence",
])
def test_required_config_keys(key: str) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    if key in ("name_rois", "background_rois"):
        del config["layouts"][0][key]
    else:
        del config[key]
    with pytest.raises(ValueError, match=key):
        RewardDialogDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize(("key", "field", "value"), [
    ("title", "threshold", -0.1), ("footer", "threshold", float("nan")),
    ("title", "template", None), ("footer", "roi", "missing"), ("title", "crop", [0, 0, 10, 10]),
])
def test_invalid_template_config(key: str, field: str, value: object) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    config = deepcopy(config)
    config[key][field] = value
    with pytest.raises(ValueError):
        RewardDialogDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize(("key", "field"), [
    (key, field) for key in ("title", "footer") for field in ("roi", "template", "crop", "threshold")
])
def test_required_template_config_keys(key: str, field: str) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    del config[key][field]
    with pytest.raises(ValueError):
        RewardDialogDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


def test_cadence_and_state_wiring() -> None:
    d = detector()
    updater = GameStateUpdater({"reward_dialog": d}, load_health_config(CONFIG, "s09"))
    image = synthetic()
    assert updater.update(StampedFrame(1, 0, image)).reward_dialog is None
    state = updater.update(StampedFrame(3, 0, image))
    assert state.reward_dialog is not None and state.reward_dialog.present and state.reward_dialog_frame_id == 3
    cached = updater.update(StampedFrame(4, 0, np.zeros_like(image)))
    assert cached.reward_dialog == state.reward_dialog and cached.reward_dialog_frame_id == 3
    absent = updater.update(StampedFrame(6, 0, np.zeros_like(image)))
    assert absent.reward_dialog is not None and not absent.reward_dialog.present and absent.reward_dialog_frame_id == 6
    assert GameState(0, 0, False, 0).reward_dialog is None
    assert GameState(0, 0, False, 0).reward_dialog_frame_id is None


def test_invalid_state_result_rejected() -> None:
    updater = GameStateUpdater({"reward_dialog": lambda frame: True}, load_health_config(CONFIG, "s09"))
    with pytest.raises(TypeError, match="reward_dialog"):
        updater.update(StampedFrame(0, 0, None))


def test_detector_registry_exposes_boolean_predicate(tmp_path: Path) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "reward_dialog.yaml").read_text(encoding="utf-8"))
    for key in ("title", "footer"):
        config[key]["template"] = str(ROOT / config[key]["template"])
    (tmp_path / "reward_dialog.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    predicate = build_detector_registry(tmp_path, load_rois(CONFIG / "rois.yaml"), {}).get("reward_dialog")
    assert predicate(synthetic()) is True
    assert predicate(np.zeros((1080, 1920, 3), dtype=np.uint8)) is False


def test_invalid_frame_roi_rejected() -> None:
    with pytest.raises(ValueError, match="ROI"):
        measure(np.zeros((50, 50, 3), dtype=np.uint8))
