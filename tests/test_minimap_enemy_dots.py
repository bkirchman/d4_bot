from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
import pytest
import yaml

from framework.interfaces import StampedFrame
from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector, MinimapEnemyDotsResult
from d4_bot.enemy import EnemyConfig, load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.state import GameState, GameStateUpdater, diff


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "detectors" / "minimap_enemy_dots.yaml").read_text())


def _image() -> np.ndarray:
    return np.zeros((210, 290, 3), dtype=np.uint8)


def _dot(image: np.ndarray, x: int, y: int, hue: int = 15) -> None:
    color = cv2.cvtColor(np.array([[[hue, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[y - 1:y + 2, x - 1:x + 2] = color


def _detector(**overrides: object) -> MinimapEnemyDotsDetector:
    return MinimapEnemyDotsDetector((0, 0, 290, 210), {**CONFIG, **overrides})


def test_counts_radius_inclusive_and_ignores_red_white_and_outside() -> None:
    image = _image()
    _dot(image, 145, 105)
    _dot(image, 205, 105)
    _dot(image, 206, 115)
    _dot(image, 130, 105, hue=0)
    image[95:98, 130:133] = 255
    result = _detector(radius_px=60).detect(image)
    assert result.dots_total == 3
    assert result.dots_in_radius == 2
    assert result.present
    assert result.diagnostic_counts == {40: 1, 60: 2, 80: 3, 100: 3}
    assert not _detector(radius_px=60, min_dots=3).detect(image).present


def test_area_boundaries_and_center_override() -> None:
    image = _image()
    color = cv2.cvtColor(np.array([[[15, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[10:12, 10:13] = color
    image[20:26, 20:30] = color
    image[40:41, 40:45] = color
    image[50:57, 50:59] = color
    result = _detector(center_offset=[0, 0], radius_px=100).detect(image)
    assert result.dots_total == 2
    assert result.dots_in_radius == 2


def test_cadence_uses_real_frame_parity_and_returns_none_on_skipped_ticks() -> None:
    detector = _detector()
    assert detector.update(StampedFrame(3, 0, _image())) is None
    assert detector.last_inference_frame_id is None
    assert detector.update(StampedFrame(4, 0, _image())) is not None
    assert detector.last_inference_frame_id == 4
    assert detector.update(StampedFrame(5, 0, _image())) is None
    assert detector.last_inference_frame_id == 4


@pytest.mark.parametrize("key", [
    "hue_range", "saturation_min", "value_min", "min_area", "max_area", "center_offset",
    "radius_px", "min_dots", "diagnostic_radii", "cadence",
])
def test_required_detector_keys(key: str) -> None:
    config = dict(CONFIG)
    del config[key]
    with pytest.raises(ValueError, match=key):
        MinimapEnemyDotsDetector((0, 0, 290, 210), config)


@pytest.mark.parametrize("key,value", [
    ("hue_range", [8, True]), ("hue_range", [22, 8]), ("saturation_min", True),
    ("value_min", 256), ("min_area", 0), ("max_area", 5), ("radius_px", 0),
    ("min_dots", 1.5), ("cadence", 0), ("diagnostic_radii", [40, 40]),
    ("diagnostic_radii", [False]), ("center_offset", [290, 105]),
])
def test_invalid_detector_config(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        _detector(**{key: value})


def test_builder_include_and_season_override() -> None:
    config_dir = ROOT / "configs"
    detectors = build_detectors(
        config_dir / "detectors", load_rois(config_dir / "rois.yaml"),
        {"detectors": {"minimap_enemy_dots": {"radius_px": 80}}},
        include=["minimap_enemy_dots"],
    )
    assert detectors["minimap_enemy_dots"].radius_px == 80


def test_registry_returns_boolean_predicate(tmp_path: Path) -> None:
    detector_dir = tmp_path / "detectors"
    detector_dir.mkdir()
    (detector_dir / "minimap_enemy_dots.yaml").write_text(yaml.safe_dump(CONFIG))
    registry = build_detector_registry(detector_dir, {"minimap": (0, 0, 290, 210)}, {})
    image = _image()
    _dot(image, 140, 105)
    _dot(image, 150, 105)
    assert registry.get("minimap_enemy_dots")(image) is True
    assert registry.get("minimap_enemy_dots")(_image()) is False


def test_enemy_config_nearby_validation_and_override(tmp_path: Path) -> None:
    values = {"enter_evaluations": 2, "exit_evaluations": 3,
              "nearby_enter_evaluations": 2, "nearby_exit_evaluations": 3}
    path = tmp_path / "enemy.yaml"
    path.write_text(yaml.safe_dump(values))
    for key in ("nearby_enter_evaluations", "nearby_exit_evaluations"):
        for value in (None, True, 0, "2", 1.5):
            path.write_text(yaml.safe_dump({**values, key: value}))
            with pytest.raises(ValueError, match=key):
                load_enemy_config(tmp_path, "test")
        missing = dict(values)
        del missing[key]
        path.write_text(yaml.safe_dump(missing))
        with pytest.raises(ValueError, match=key):
            load_enemy_config(tmp_path, "test")
    path.write_text(yaml.safe_dump(values))
    override = tmp_path / "seasons" / "test" / "overrides.yaml"
    override.parent.mkdir(parents=True)
    override.write_text(yaml.safe_dump({"enemy": {"nearby_enter_evaluations": 4}}))
    assert load_enemy_config(tmp_path, "test").nearby_enter_evaluations == 4
    assert EnemyConfig(2, 3).nearby_enter_evaluations is None


def test_state_debounces_distinct_evaluations_and_combines_without_changing_bar_edge() -> None:
    detector = _detector()
    updater = GameStateUpdater(
        {"minimap_enemy_dots": detector}, load_health_config(ROOT / "configs", "s09"), EnemyConfig(2, 3, 2, 3),
    )
    image = _image()
    _dot(image, 140, 105)
    _dot(image, 150, 105)
    states = [updater.update(StampedFrame(i, float(i), image)) for i in range(5)]
    assert [state.enemy_nearby for state in states] == [False, False, True, True, True]
    assert states[2].enemy_nearby_frame_id == 2
    assert states[3].enemy_nearby_frame_id == 2
    assert states[3].enemy_engaged
    assert not diff(states[1], states[2]).enemy_appeared
    empty = _image()
    states = [updater.update(StampedFrame(i, float(i), empty)) for i in range(5, 11)]
    assert [state.enemy_nearby for state in states] == [True, True, True, True, True, False]


def test_combined_frame_id_is_latest_even_if_signal_false() -> None:
    state = GameState(10, 1.0, False, 10, enemy_present=True, enemy_present_frame_id=4,
                      enemy_nearby=False, enemy_nearby_frame_id=8)
    assert state.enemy_engaged
    assert state.enemy_engaged_frame_id == 8
    assert replace(state, enemy_present=False).enemy_engaged is False


def test_legacy_config_without_minimap_detector_remains_usable() -> None:
    updater = GameStateUpdater({}, load_health_config(ROOT / "configs", "s09"), EnemyConfig(2, 3))
    state = updater.update(StampedFrame(1, 0.0, _image()))
    assert not state.enemy_nearby
    assert state.enemy_nearby_frame_id is None
    assert state.minimap_enemy_dots is None


def test_single_dot_within_radius_is_present_with_shipped_config() -> None:
    detector = _detector()
    assert detector.min_dots == 1
    image = _image()
    _dot(image, 145 + detector.radius_px, 105)

    result = detector.detect(image)

    assert result.dots_total == 1
    assert result.dots_in_radius == 1
    assert result.present is True
    assert detector.detect(_image()).present is False
