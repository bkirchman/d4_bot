from __future__ import annotations

from pathlib import Path
from dataclasses import FrozenInstanceError, replace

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


@pytest.mark.parametrize("hsv", [(12, 120, 170), (12, 170, 210)])
def test_measured_dot_colours_produce_single_blob_and_correct_offset(hsv: tuple[int, int, int]) -> None:
    image = _image()
    colour = cv2.cvtColor(np.array([[hsv]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[114:117, 164:167] = colour

    result = _detector().detect(image)

    assert result.dots_total == 1
    dot = result.dots[0]
    assert dot.dx == pytest.approx(20, abs=0.5)
    assert dot.dy == pytest.approx(10, abs=0.5)
    assert dot.area == 9
    assert dot.est_count == 1
    assert result.est_in_radius == 1
    assert result.present


@pytest.mark.parametrize("hsv", [(5, 200, 130), (3, 230, 110)])
def test_map_and_path_colours_are_not_detected(hsv: tuple[int, int, int]) -> None:
    image = _image()
    colour = cv2.cvtColor(np.array([[hsv]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[104:107, 144:147] = colour
    result = _detector().detect(image)
    assert result.dots_total == result.est_in_radius == 0
    assert result.dots == ()
    assert result.nearest_cluster is None
    assert not result.present


def test_merged_blob_estimates_two_enemies_and_present_uses_estimated_count() -> None:
    image = _image()
    colour = cv2.cvtColor(np.array([[[12, 170, 210]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[103:107, 153:158] = colour
    result = _detector(min_dots=2).detect(image)
    assert result.dots_total == result.dots_in_radius == 1
    assert result.dots[0].area == 20
    assert result.dots[0].est_count == result.est_in_radius == 2
    assert result.present
    assert result.diagnostic_counts == {40: 1, 60: 1, 80: 1, 100: 1}
    assert not _detector(min_dots=3).detect(image).present


def test_dots_sorted_by_distance_and_nearest_cluster_is_pair_mean() -> None:
    image = _image()
    for x in (175, 185, 225):
        _dot(image, x, 105)
    result = _detector().detect(image)
    assert [dot.dx for dot in result.dots] == [30, 40, 80]
    cluster = result.nearest_cluster
    assert cluster is not None
    assert (cluster.dx, cluster.dy, cluster.distance, cluster.est_count) == (35, 0, 35, 2)


def test_nearest_cluster_uses_est_count_weighted_mean() -> None:
    image = _image()
    _dot(image, 175, 105)
    colour = cv2.cvtColor(np.array([[[15, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[104:106, 181:191] = colour
    result = _detector().detect(image)
    cluster = result.nearest_cluster
    assert cluster is not None
    assert cluster.est_count == 3
    assert cluster.dx == pytest.approx((30 + 40.5 * 2) / 3)
    assert cluster.dy == pytest.approx(-1 / 3)
    assert cluster.distance == pytest.approx(np.hypot(cluster.dx, cluster.dy))


def test_nearest_cluster_radius_inclusive_and_not_transitive() -> None:
    image = _image()
    for x in (175, 195, 215):
        _dot(image, x, 105)
    result = _detector().detect(image)
    cluster = result.nearest_cluster
    assert cluster is not None
    assert (cluster.dx, cluster.dy, cluster.est_count) == (40, 0, 2)


def test_nearest_cluster_requires_seed_within_inclusive_bearing_radius() -> None:
    image = _image()
    _dot(image, 245, 105)
    result = _detector().detect(image)
    assert result.nearest_cluster is not None
    assert result.nearest_cluster.distance == 100
    image = _image()
    _dot(image, 246, 105)
    result = _detector().detect(image)
    assert result.dots_total == 1
    assert result.nearest_cluster is None


def test_cluster_includes_neighbours_beyond_seed_bearing_radius() -> None:
    image = _image()
    _dot(image, 240, 105)
    _dot(image, 250, 105)
    cluster = _detector().detect(image).nearest_cluster
    assert cluster is not None
    assert (cluster.dx, cluster.est_count) == (100, 2)


def test_dot_below_player_has_positive_dy_with_roi_and_center_offsets() -> None:
    image = np.zeros((230, 320, 3), dtype=np.uint8)
    _dot(image, 130, 120)
    detector = MinimapEnemyDotsDetector(
        (10, 20, 290, 210), {**CONFIG, "center_offset": [120, 80]},
    )
    result = detector.detect(image)
    assert result.dots[0].dx == 0
    assert result.dots[0].dy == 20


def test_area_filters_reject_fragments_and_large_icon() -> None:
    image = _image()
    colour = cv2.cvtColor(np.array([[[12, 120, 170]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[100:102, 140:142] = colour
    image[110:115, 150:179] = colour
    result = _detector().detect(image)
    assert result.dots == ()
    assert result.est_in_radius == 0


@pytest.mark.parametrize("key", ["single_dot_area", "bearing_radius_px", "cluster_radius_px"])
def test_new_detector_keys_are_required(key: str) -> None:
    config = dict(CONFIG)
    del config[key]
    with pytest.raises(ValueError, match=key):
        MinimapEnemyDotsDetector((0, 0, 290, 210), config)


@pytest.mark.parametrize("key", ["single_dot_area", "bearing_radius_px", "cluster_radius_px"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, None, "10"])
def test_new_detector_keys_reject_invalid_positive_integers(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        _detector(**{key: value})


def test_cluster_radius_cannot_exceed_bearing_radius() -> None:
    with pytest.raises(ValueError, match="cluster_radius_px"):
        _detector(cluster_radius_px=101)
    _detector(cluster_radius_px=100)


def test_blob_and_cluster_records_are_frozen_and_slotted() -> None:
    image = _image()
    _dot(image, 165, 105)
    result = _detector().detect(image)
    assert isinstance(result.dots, tuple)
    assert result.nearest_cluster is not None
    for record in (result.dots[0], result.nearest_cluster):
        assert not hasattr(record, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(record, "dx", 1.0)


@pytest.mark.parametrize("with_cluster", [False, True])
def test_verbose_state_logs_estimate_and_formatted_nearest_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_cluster: bool,
) -> None:
    from test_run_combat import Stack

    image = _image()
    if with_cluster:
        _dot(image, 165, 115)
    result = _detector(min_dots=2).detect(image)
    stack = Stack(tmp_path, monkeypatch, enemy=lambda _: False, config={"idle_clear_seconds": 0.6})
    build_detectors = stack.deps.build_detectors

    def detectors(*args, **kwargs):
        built = build_detectors(*args, **kwargs)
        built["minimap_enemy_dots"].result = lambda _: result
        return built

    stack.deps = replace(stack.deps, build_detectors=detectors)
    assert stack.run("--skip-opener", "--verbose") == 0
    lines = [line for line in stack.stdout.getvalue().splitlines() if "enemy_present=" in line]
    assert lines
    expected = "est_in_radius=1 nearest=20.0,10.0,22.4,1" if with_cluster else "est_in_radius=0 nearest=None"
    assert all(expected in line for line in lines)
