from __future__ import annotations

from pathlib import Path
from dataclasses import FrozenInstanceError, replace
import math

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


def test_counts_radius_inclusive_and_ignores_non_engaging_red_and_white() -> None:
    image = _image()
    _dot(image, 145, 105)
    _dot(image, 205, 105)
    _dot(image, 206, 115)
    _dot(image, 130, 105, hue=0)
    image[95:98, 130:133] = 255
    result = _detector(radius_px=60, engage_bands=["orange"]).detect(image)
    assert result.dots_total == 3
    assert result.dots_in_radius == 2
    assert result.present
    assert result.diagnostic_counts == {40: 1, 60: 2, 80: 3, 100: 3}
    assert result.by_band["red"].dots_total == 1
    assert not _detector(radius_px=60, min_dots=3, engage_bands=["orange"]).detect(image).present


def test_area_boundaries_and_center_override() -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[0].pop("icon_min_area", None)
    image = _image()
    color = cv2.cvtColor(np.array([[[15, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[10:12, 10:13] = color
    image[20:26, 20:30] = color
    image[40:41, 40:45] = color
    image[50:57, 50:59] = color
    result = _detector(center_offset=[0, 0], radius_px=100, bands=bands).detect(image)
    assert result.dots_total == 2
    assert result.dots_in_radius == 2


def test_icon_threshold_filters_orange_but_not_red_and_preserves_estimates() -> None:
    image = _image()
    orange = cv2.cvtColor(np.array([[[15, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    red = cv2.cvtColor(np.array([[[3, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[90:94, 120:130] = orange
    image[94, 120] = orange
    image[90:96, 140:147] = orange
    image[110:116, 140:150] = orange
    image[110:115, 160:169] = red

    result = _detector().detect(image)

    assert sorted((dot.band, dot.area, dot.est_count) for dot in result.dots) == [
        ("orange", 41, 4), ("red", 45, 4),
    ]
    assert result.icons_ignored == 2
    assert result.dots_total == result.dots_in_radius == 2
    assert result.est_in_radius == 8
    assert result.present
    assert result.by_band["orange"].dots_total == 1
    assert result.by_band["red"].dots_total == 1
    assert result.diagnostic_counts == {40: 2, 60: 2, 80: 2, 100: 2}


def test_icon_inside_radius_does_not_contribute_to_any_summary() -> None:
    image = _image()
    colour = cv2.cvtColor(np.array([[[15, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[102:108, 142:149] = colour
    result = _detector().detect(image)
    assert result.icons_ignored == 1
    assert result.dots == ()
    assert result.dots_total == result.dots_in_radius == result.est_in_radius == 0
    assert not result.present
    assert result.nearest_cluster is None
    assert result.by_band["orange"].dots_total == result.by_band["orange"].est_in_radius == 0
    assert result.by_band["orange"].nearest_cluster is None
    assert all(count == 0 for count in result.diagnostic_counts.values())


@pytest.mark.parametrize("option", ["absent", "null"])
def test_icon_filter_absent_or_null_preserves_legacy_results(option: str) -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[0].pop("icon_min_area")
    if option == "null":
        bands[0]["icon_min_area"] = None
    image = _image()
    colour = cv2.cvtColor(np.array([[[15, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[102:108, 142:152] = colour
    detector = _detector(bands=bands)
    result = detector.detect(image)
    _assert_orange_parity(image, _detector(bands=[bands[0]], engage_bands=["orange"]))
    assert result.icons_ignored == 0
    assert result.dots[0].area == 60
    assert result.dots_in_radius == 1 and result.est_in_radius == 6 and result.present


@pytest.mark.parametrize("band_index", [0, 1], ids=["orange", "red"])
@pytest.mark.parametrize("value", [True, False, 1.5, "42", 0, 1, 6, 61])
def test_invalid_icon_min_area(band_index: int, value: object) -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[band_index]["icon_min_area"] = value
    with pytest.raises(ValueError, match="icon_min_area"):
        _detector(bands=bands)


def test_icon_filter_band_settings_and_non_engaging_count() -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[1]["icon_min_area"] = 60
    detector = _detector(bands=bands, engage_bands=["orange"])
    for configured, parsed in zip(bands, detector.bands):
        assert parsed.name == configured["name"]
        assert parsed.hue_range == tuple(configured["hue_range"])
        assert parsed.saturation_min == configured["saturation_min"]
        assert parsed.value_min == configured["value_min"]
        assert parsed.icon_min_area == configured["icon_min_area"]
    image = _image()
    red = cv2.cvtColor(np.array([[[3, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[102:108, 142:152] = red
    result = detector.detect(image)
    assert result.icons_ignored == 1
    assert result.by_band["red"].dots_total == 0
    assert not result.present


@pytest.mark.parametrize("value", [True, False, -1, 256, 160.5, "160"])
def test_invalid_mean_value_min(value: object) -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[1]["mean_value_min"] = value
    with pytest.raises(ValueError, match="mean_value_min"):
        _detector(bands=bands)


@pytest.mark.parametrize("value", [None, "absent"])
def test_mean_value_gate_optional_and_red_only(value: object) -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    if value == "absent":
        bands[1].pop("mean_value_min")
    else:
        bands[1]["mean_value_min"] = value
    hsv = np.zeros((210, 290, 3), dtype=np.uint8)
    hsv[100:103, 140:143] = (5, 180, 155)
    hsv[100:103, 150:153] = (15, 180, 165)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    baseline = _detector(bands=bands).detect(image)
    filtered = _detector().detect(image)
    assert baseline.by_band["red"].dots_total == 1
    assert filtered.by_band["red"].dots_total == 0
    assert baseline.by_band["orange"] == filtered.by_band["orange"]
    assert [dot for dot in baseline.dots if dot.band == "orange"] == list(filtered.dots)
    assert filtered.nearest_cluster is not None
    assert filtered.nearest_cluster.dx == 6
    assert filtered.dots_total == filtered.dots_in_radius == filtered.est_in_radius == 1
    assert all(count == 1 for count in filtered.diagnostic_counts.values())


def test_mean_value_gate_uses_component_mean_and_inclusive_boundary() -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[1]["mean_value_min"] = 160
    hsv = np.zeros((210, 290, 3), dtype=np.uint8)
    hsv[100:103, 140:143] = (0, 255, 160)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert _detector(bands=bands).detect(image).by_band["red"].dots_total == 1
    hsv[101, 141, 2] = 159
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert _detector(bands=bands).detect(image).by_band["red"].dots_total == 0
    bands[1]["mean_value_min"] = None
    assert _detector(bands=bands).detect(image).by_band["red"].dots_total == 1


def _loot_frame() -> np.ndarray:
    image = _image()
    orange = cv2.cvtColor(np.array([[[17, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[80:92, 130:140] = orange  # star, area 120, centre (134.5, 85.5)
    _dot(image, 125, 90)  # piece, 10.5 px away
    _dot(image, 134, 99)  # piece, 13.5 px away
    return image


def _without_loot_icon() -> list[dict]:
    return [{key: value for key, value in band.items() if key != "loot_icon"} for band in CONFIG["bands"]]


def test_loot_star_and_its_pieces_are_ignored() -> None:
    result = _detector().detect(_loot_frame())
    assert result.loot_ignored == 3
    assert result.dots_total == 0
    assert result.icons_ignored == 0


def test_loot_star_keeps_red_dot_beside_it_and_orange_dot_outside_radius() -> None:
    image = _loot_frame()
    _dot(image, 144, 86, hue=0)
    _dot(image, 150, 86)  # 15.5 px away
    result = _detector().detect(image)
    assert result.by_band["red"].dots_total == 1
    assert result.by_band["orange"].dots_total == 1
    assert result.loot_ignored == 3


def test_without_loot_icon_the_pieces_still_count() -> None:
    result = _detector(bands=_without_loot_icon()).detect(_loot_frame())
    assert result.loot_ignored == 0
    assert result.by_band["orange"].dots_total == 2


@pytest.mark.parametrize("key,value", [
    ("min_area", 5), ("max_area", 59), ("mean_hue_min", "15.7"),
    ("mean_hue_min", 180), ("fragment_radius_px", 0),
])
def test_invalid_loot_icon(key: str, value: object) -> None:
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[0]["loot_icon"] = {**bands[0]["loot_icon"], key: value}
    with pytest.raises(ValueError, match=key):
        _detector(bands=bands)


def _recorded(number: int) -> np.ndarray:
    path = ROOT / "frames" / "helltide_run_01" / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip("recorded frame unavailable")
    return cv2.imread(str(path))


@pytest.mark.parametrize("number,star", [
    (4096, (136.6, 86.1)), (5266, (136.7, 86.0)), (7411, (139.0, 87.5)), (8386, (139.8, 88.2)),
])
def test_recorded_star_pieces_are_dropped(number: int, star: tuple[float, float]) -> None:
    rois = load_rois(ROOT / "configs" / "rois.yaml")
    image = _recorded(number)
    before = MinimapEnemyDotsDetector(rois["minimap"], {**CONFIG, "bands": _without_loot_icon()}).detect(image)
    after = MinimapEnemyDotsDetector(rois["minimap"], CONFIG).detect(image)
    distance = lambda dot: math.dist((dot.dx + 145, dot.dy + 105), star)
    orange = [dot for dot in before.dots if dot.band == "orange"]
    assert any(distance(dot) <= 14 for dot in orange)
    assert list(after.dots) == [dot for dot in before.dots if dot.band != "orange" or distance(dot) > 14]


def test_recording_before_the_loot_has_no_anchors() -> None:
    detector = MinimapEnemyDotsDetector(load_rois(ROOT / "configs" / "rois.yaml")["minimap"], CONFIG)
    for number in range(1, 3901, 60):
        assert detector.detect(_recorded(number)).loot_ignored == 0, number


def test_cadence_uses_real_frame_parity_and_returns_none_on_skipped_ticks() -> None:
    detector = _detector()
    assert detector.update(StampedFrame(3, 0, _image())) is None
    assert detector.last_inference_frame_id is None
    assert detector.update(StampedFrame(4, 0, _image())) is not None
    assert detector.last_inference_frame_id == 4
    assert detector.update(StampedFrame(5, 0, _image())) is None
    assert detector.last_inference_frame_id == 4


@pytest.mark.parametrize("key", [
    "bands", "engage_bands", "min_area", "max_area", "center_offset",
    "radius_px", "min_dots", "diagnostic_radii", "cadence",
])
def test_required_detector_keys(key: str) -> None:
    config = dict(CONFIG)
    del config[key]
    with pytest.raises(ValueError, match=key):
        MinimapEnemyDotsDetector((0, 0, 290, 210), config)


@pytest.mark.parametrize("key,value", [
    ("min_area", 0), ("max_area", 5), ("radius_px", 0),
    ("min_dots", 1.5), ("cadence", 0), ("diagnostic_radii", [40, 40]),
    ("diagnostic_radii", [False]), ("center_offset", [290, 105]),
])
def test_invalid_detector_config(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        _detector(**{key: value})


@pytest.mark.parametrize("bands", [
    None, [], {}, [None], [{}], [{"name": ""}], [{"name": "  "}],
    [CONFIG["bands"][0], CONFIG["bands"][0]],
])
def test_invalid_bands(bands: object) -> None:
    with pytest.raises(ValueError, match="band"):
        _detector(bands=bands)


@pytest.mark.parametrize("key,value", [
    ("hue_range", [8, True]), ("hue_range", [-1, 8]), ("hue_range", [0, 180]),
    ("hue_range", [8]), ("saturation_min", True), ("saturation_min", -1),
    ("value_min", 256),
])
def test_invalid_band_values(key: str, value: object) -> None:
    band = {**CONFIG["bands"][0], key: value}
    with pytest.raises(ValueError, match=key):
        _detector(bands=[band], engage_bands=["orange"])


@pytest.mark.parametrize("key", ["hue_range", "saturation_min", "value_min"])
def test_required_band_keys(key: str) -> None:
    band = dict(CONFIG["bands"][0])
    del band[key]
    with pytest.raises(ValueError, match=key):
        _detector(bands=[band], engage_bands=["orange"])


@pytest.mark.parametrize("engage_bands", [None, [], "orange", ["unknown"], ["orange", "unknown"], [None]])
def test_invalid_engage_bands(engage_bands: object) -> None:
    with pytest.raises(ValueError, match="engage_bands"):
        _detector(engage_bands=engage_bands)


@pytest.mark.parametrize("red_hue", [175, 3])
@pytest.mark.parametrize("engage_bands", [["orange", "red"], ["orange"]])
def test_bands_wrap_and_combined_engagement(red_hue: int, engage_bands: list[str]) -> None:
    image = _image()
    _dot(image, 155, 105)
    _dot(image, 165, 105, hue=red_hue)
    result = _detector(engage_bands=engage_bands).detect(image)
    assert result.by_band["orange"].dots_total == 1
    assert result.by_band["red"].dots_total == 1
    assert result.by_band["orange"].est_in_radius == result.by_band["red"].est_in_radius == 1
    assert result.by_band["orange"].nearest_cluster.distance == 10
    assert result.by_band["red"].nearest_cluster.distance == 20
    count = len(engage_bands)
    assert result.dots_total == result.dots_in_radius == result.est_in_radius == count
    assert result.present
    assert result.diagnostic_counts == {40: count, 60: count, 80: count, 100: count}
    assert [dot.band for dot in result.dots] == engage_bands
    assert result.nearest_cluster.est_count == count
    assert result.nearest_cluster.distance == (15 if count == 2 else 10)


def test_non_engaging_band_does_not_trigger_presence_or_combined_cluster() -> None:
    image = _image()
    _dot(image, 155, 105, hue=3)
    result = _detector(engage_bands=["orange"]).detect(image)
    assert not result.present
    assert result.dots_total == result.dots_in_radius == result.est_in_radius == 0
    assert result.dots == () and result.nearest_cluster is None
    assert result.by_band["red"].dots_total == 1
    assert result.by_band["red"].nearest_cluster.distance == 10


def test_touching_different_bands_remain_separate_blobs() -> None:
    image = _image()
    _dot(image, 150, 105, hue=15)
    _dot(image, 153, 105, hue=3)
    result = _detector().detect(image)
    assert [(dot.band, dot.area) for dot in result.dots] == [("orange", 9), ("red", 9)]
    assert result.nearest_cluster.est_count == 2


def test_red_wrap_mask_merges_touching_hues_and_applies_area_estimate() -> None:
    image = _image()
    _dot(image, 150, 105, hue=175)
    _dot(image, 153, 105, hue=3)
    result = _detector(min_dots=2).detect(image)
    assert result.by_band["red"].dots_total == 1
    assert result.by_band["red"].est_in_radius == 2
    assert result.dots[0].area == 18
    assert result.dots[0].est_count == 2
    assert result.present


def test_band_summaries_obey_bearing_radius_and_area_filters() -> None:
    image = _image()
    _dot(image, 145 + CONFIG["bearing_radius_px"] + 1, 105, hue=175)
    colour = cv2.cvtColor(np.array([[[3, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[100:102, 140:142] = colour
    image[110:115, 150:179] = colour
    result = _detector().detect(image)
    assert result.by_band["red"].dots_total == 1
    assert result.by_band["red"].est_in_radius == 0
    assert result.by_band["red"].nearest_cluster is None


@pytest.mark.parametrize("hue", [3, 15, 175])
def test_each_engaging_band_drives_debounced_nearby(hue: int) -> None:
    detector = _detector()
    updater = GameStateUpdater(
        {"minimap_enemy_dots": detector}, load_health_config(ROOT / "configs", "s09"), EnemyConfig(2, 3, 2, 3),
    )
    image = _image()
    _dot(image, 155, 105, hue=hue)
    states = [updater.update(StampedFrame(i, float(i), image)) for i in range(3)]
    assert [state.enemy_nearby for state in states] == [False, False, True]
    assert states[-1].enemy_engaged


def _legacy_orange_result(image: np.ndarray, detector: MinimapEnemyDotsDetector) -> dict:
    x, y, width, height = detector.roi
    hsv = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((10, 100, 160), dtype=np.uint8), np.array((18, 255, 255), dtype=np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dots = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if detector.min_area <= area <= detector.max_area:
            dots.append((
                float(centroids[index][0] - detector.center[0]),
                float(centroids[index][1] - detector.center[1]),
                area, max(1, round(area / detector.single_dot_area)),
            ))
    dots.sort(key=lambda dot: dot[0] ** 2 + dot[1] ** 2)
    distances = [dot[0] ** 2 + dot[1] ** 2 for dot in dots]
    estimate = sum(dot[3] for dot, distance in zip(dots, distances) if distance <= detector.radius_px ** 2)
    cluster = None
    if dots and distances[0] <= detector.bearing_radius_px ** 2:
        nearest = dots[0]
        members = [dot for dot in dots if (dot[0] - nearest[0]) ** 2 + (dot[1] - nearest[1]) ** 2 <= detector.cluster_radius_px ** 2]
        n = sum(dot[3] for dot in members)
        dx = sum(dot[0] * dot[3] for dot in members) / n
        dy = sum(dot[1] * dot[3] for dot in members) / n
        cluster = (dx, dy, math.hypot(dx, dy), n)
    return {
        "dots_total": len(dots),
        "dots_in_radius": sum(distance <= detector.radius_px ** 2 for distance in distances),
        "present": estimate >= detector.min_dots,
        "diagnostic_counts": {radius: sum(distance <= radius ** 2 for distance in distances) for radius in detector.diagnostic_radii},
        "dots": dots,
        "est_in_radius": estimate,
        "nearest_cluster": cluster,
    }


def _assert_orange_parity(image: np.ndarray, detector: MinimapEnemyDotsDetector) -> None:
    expected = _legacy_orange_result(image, detector)
    result = detector.detect(image)
    for key in ("dots_total", "dots_in_radius", "present", "diagnostic_counts", "est_in_radius"):
        assert getattr(result, key) == expected[key]
    assert [(dot.dx, dot.dy, dot.area, dot.est_count) for dot in result.dots] == expected["dots"]
    cluster = result.nearest_cluster
    assert (None if cluster is None else (cluster.dx, cluster.dy, cluster.distance, cluster.est_count)) == expected["nearest_cluster"]
    assert all(dot.band == "orange" for dot in result.dots)
    assert result.by_band["orange"].dots_total == result.dots_total
    assert result.by_band["orange"].est_in_radius == result.est_in_radius
    assert result.by_band["orange"].nearest_cluster == result.nearest_cluster


def test_orange_only_parity_synthetic() -> None:
    image = _image()
    for x, y, hue in [(155, 105, 15), (170, 105, 15), (245, 105, 15), (140, 105, 3)]:
        _dot(image, x, y, hue)
    image[90:94, 175:180] = cv2.cvtColor(np.array([[[12, 170, 210]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    _assert_orange_parity(image, _detector(bands=[CONFIG["bands"][0]], engage_bands=["orange"]))


def _real_frame(run: str, number: int) -> np.ndarray:
    path = ROOT / "frames" / run / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"frame not present: {path}")
    image = cv2.imread(str(path))
    assert image is not None, f"could not read {path}"
    return image


def test_orange_only_parity_real_frame() -> None:
    detector = MinimapEnemyDotsDetector(
        tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"]),
        {**CONFIG, "bands": [CONFIG["bands"][0]], "engage_bands": ["orange"]},
    )
    _assert_orange_parity(_real_frame("combat_run_13", 500), detector)


def test_real_frame_red_objectives_and_no_orange_in_radius() -> None:
    detector = MinimapEnemyDotsDetector(tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"]), CONFIG)
    result = detector.detect(_real_frame("combat_run_17", 600))
    assert result.by_band["red"].dots_total >= 10
    assert result.by_band["orange"].est_in_radius == 0


def test_real_frame_orange_enemies_and_no_red() -> None:
    detector = MinimapEnemyDotsDetector(tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"]), CONFIG)
    result = detector.detect(_real_frame("combat_run_19", 500))
    assert result.by_band["orange"].dots_total >= 5
    assert result.by_band["red"].dots_total == 0


@pytest.mark.slow
@pytest.mark.parametrize("run,frames,before,after", [
    ("red_area_01", 100, 192, 0),
    ("combat_run_17", 993, 21846, 21846),
    ("clear_run_09", 1308, 20446, 20304),
])
def test_red_terrain_gate_recording_replay(run: str, frames: int, before: int, after: int) -> None:
    paths = sorted((ROOT / "frames" / run / "frames").glob("frame_*.jpg"))
    if not paths:
        pytest.skip(f"recording not present: {run}")
    assert len(paths) == frames
    roi = tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"])
    baseline_bands = [dict(band) for band in CONFIG["bands"]]
    baseline_bands[1].pop("mean_value_min")
    baseline = MinimapEnemyDotsDetector(roi, {**CONFIG, "bands": baseline_bands})
    filtered = MinimapEnemyDotsDetector(roi, CONFIG)
    counts = [0, 0]
    for path in paths:
        image = cv2.imread(str(path))
        assert image is not None
        old, new = baseline.detect(image), filtered.detect(image)
        old_red = [dot for dot in old.dots if dot.band == "red"]
        new_red = [dot for dot in new.dots if dot.band == "red"]
        counts[0] += len(old_red)
        counts[1] += len(new_red)
        assert old.by_band["orange"] == new.by_band["orange"]
        assert [d for d in old.dots if d.band == "orange"] == [d for d in new.dots if d.band == "orange"]
        if run == "red_area_01":
            assert not new_red, path.name
        elif run == "combat_run_17":
            assert old == new, path.name
        else:
            for dot in old_red:
                if dot not in new_red:
                    # The red minimap border appears after the objective completes.
                    assert int(path.stem.split("_")[-1]) >= 1247
                    assert min(roi[2] / 2 - abs(dot.dx), roi[3] / 2 - abs(dot.dy)) <= 2
    assert counts == [before, after]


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
    radius = CONFIG["bearing_radius_px"]
    image = _image()
    _dot(image, 145 + radius, 105)
    result = _detector().detect(image)
    assert result.nearest_cluster is not None
    assert result.nearest_cluster.distance == radius
    image = _image()
    _dot(image, 145 + radius + 1, 105)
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
    radius = CONFIG["bearing_radius_px"]
    with pytest.raises(ValueError, match="cluster_radius_px"):
        _detector(cluster_radius_px=radius + 1)
    _detector(cluster_radius_px=radius)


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
        _dot(image, 175, 115, hue=3)
    result = _detector(min_dots=2, engage_bands=["orange"]).detect(image)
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
    band_fields = "orange_n=1 orange_near=22.4 red_n=1 red_near=31.6" if with_cluster else "orange_n=0 orange_near=None red_n=0 red_near=None"
    assert all(band_fields in line for line in lines)
