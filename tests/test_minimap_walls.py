from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector
from d4_bot.minimap_walls import (
    WallMap,
    find_route,
    minimap_shift,
    read_walls,
    straight_line_clear,
)
from d4_bot.minimap_walls_config import load_minimap_walls_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_minimap_walls_config(ROOT / "configs")
SIZE = 101
CENTRE = SIZE // 2


def walls(*rects):
    """A wall map with filled (x0, y0, x1, y1) rectangles given as offsets from the player."""
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    for x0, y0, x1, y1 in rects:
        mask[CENTRE + y0:CENTRE + y1 + 1, CENTRE + x0:CENTRE + x1 + 1] = True
    return WallMap(mask, 1.0, True, (CENTRE, CENTRE))


def test_open_map_routes_straight_to_the_goal():
    route = find_route(walls(), (30, 0), CONFIG)
    assert route.points[-1] == (30.0, 0.0)
    assert route.length == pytest.approx(30, abs=3)
    assert route.waypoint[0] == pytest.approx(CONFIG.lookahead_px, abs=CONFIG.cell_px)


def test_route_goes_through_the_gap_in_a_wall():
    wall_map = walls((12, -50, 16, 14), (12, 30, 16, 50))
    assert not straight_line_clear(wall_map, (30, 0), CONFIG)
    route = find_route(wall_map, (30, 0), CONFIG)
    assert any(12 <= x <= 16 and 14 < y < 30 for x, y in route.points)
    assert route.length > 40


def test_closed_wall_has_no_route():
    assert find_route(walls((12, -50, 16, 50)), (30, 0), CONFIG) is None


def test_route_leaves_a_u_shaped_trap_backwards():
    wall_map = walls((12, -20, 16, 20), (-12, -20, 16, -16), (-12, 16, 16, 20))
    route = find_route(wall_map, (30, 0), CONFIG)
    assert min(x for x, _ in route.points) < -12


def test_goal_touching_a_wall_snaps_to_floor_only_within_reach():
    route = find_route(walls((28, -6, 40, 6)), (29, 0), CONFIG)
    assert route is not None and route.points[-1][0] < 28
    assert find_route(walls((20, -20, 48, 20)), (34, 0), CONFIG) is None


def test_extra_blocked_spot_forces_a_detour():
    straight = find_route(walls(), (30, 0), CONFIG)
    detour = find_route(walls(), (30, 0), CONFIG, extra_blocked=[(10, 0, 8)])
    assert detour.length > straight.length + 3
    assert all(math.dist(point, (10, 0)) > 8 for point in detour.points)


def test_route_never_cuts_a_wall_corner():
    exact = replace(CONFIG, cell_px=1, wall_margin_px=0, player_free_px=0)
    route = find_route(walls((1, 0, 1, 0)), (1, 1), exact)
    assert route.points == ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0))


def frame_with(crop):
    x, y, width, height = CONFIG.roi
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[y:y + height, x:x + width] = crop
    return frame


def terrain(seed=1):
    """Blobby dark walls on light floor, larger than the minimap so it can scroll."""
    noise = np.random.default_rng(seed).random((400, 500)).astype(np.float32)
    ground = np.where(cv2.GaussianBlur(noise, (0, 0), 9) > 0.5, 150, 60).astype(np.uint8)
    return cv2.cvtColor(ground, cv2.COLOR_GRAY2BGR)


def test_two_tone_map_is_readable_and_faint_or_ragged_map_is_not():
    _, _, width, height = CONFIG.roi
    clear = terrain()[:height, :width]
    assert read_walls(frame_with(clear), CONFIG).readable
    noise = np.random.default_rng(2).normal(100, 8, (height, width)).clip(0, 255).astype(np.uint8)
    faint = read_walls(frame_with(cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)), CONFIG)
    assert not faint.readable
    ragged = np.full((height, width, 3), 150, dtype=np.uint8)
    for row in range(0, height, 8):
        ragged[row:row + 4] = 60
    result = read_walls(frame_with(ragged), CONFIG)
    assert result.clarity >= CONFIG.clarity_min and not result.readable


def test_shift_of_scrolled_terrain_is_recovered():
    _, _, width, height = CONFIG.roi
    ground = terrain()
    previous = ground[50:50 + height, 50:50 + width]
    current = ground[57:57 + height, 39:39 + width]
    dx, dy, confidence = minimap_shift(frame_with(previous), frame_with(current), CONFIG)
    assert (dx, dy) == pytest.approx((11, -7), abs=1)
    assert confidence > 0.2


def test_shift_is_recovered_under_screen_fixed_lines():
    _, _, width, height = CONFIG.roi
    ground = terrain()
    frames = []
    for x, y in ((50, 50), (39, 57)):
        crop = ground[y:y + height, x:x + width].copy()
        for row in range(0, height, 16):
            crop[row:row + 2] = cv2.subtract(crop[row:row + 2], (40, 40, 40, 0))
        frames.append(frame_with(crop))
    dx, dy, confidence = minimap_shift(*frames, CONFIG)
    assert (dx, dy) == pytest.approx((11, -7), abs=1)
    assert confidence >= CONFIG.router.min_confidence


@pytest.mark.parametrize("first,second,expected", [
    (2351, 2399, (-10, -13)), (2351, 2423, (-19, -16)), (3688, 3722, (4.6, -2.3)),
])
def test_recorded_scroll_under_hatch_lines(first, second, expected):
    folder = ROOT / "frames" / "helltide_run_03" / "frames"
    paths = [folder / f"frame_{frame:08d}.jpg" for frame in (first, second)]
    if not all(path.exists() for path in paths):
        pytest.skip("recorded frames unavailable")
    dx, dy, confidence = minimap_shift(*(cv2.imread(str(path)) for path in paths), CONFIG)
    assert (dx, dy) == pytest.approx(expected, abs=1)
    assert confidence >= CONFIG.router.min_confidence


@pytest.mark.parametrize("name,value", [("clarity_min", 2), ("blur_kernel", 4), ("cell_px", 0),
                                        ("shift_search_px", 31), ("shift_patch_x", (10,))])
def test_invalid_config_is_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        replace(CONFIG, **{name: value})


def test_real_frames_stay_readable_when_as_sharp_as_live():
    folder = ROOT / "frames" / "helltide_run_04" / "frames"
    numbers = (4492, 5139, 5642, 6500)
    paths = [folder / f"frame_{number:08d}.jpg" for number in numbers]
    if not all(path.exists() for path in paths):
        pytest.skip("recorded frames unavailable")
    dots = MinimapEnemyDotsDetector(CONFIG.roi, yaml.safe_load(
        (ROOT / "configs" / "detectors" / "minimap_enemy_dots.yaml").read_text()))
    for number, path in zip(numbers, paths):
        image = cv2.imread(str(path))
        left = [(dot.dx, dot.dy) for dot in dots.detect(image).dots if dot.dx < -80]
        blurred = cv2.GaussianBlur(image, (0, 0), 1.2)
        for amount in (0, 0.5, 1):
            wall_map = read_walls(cv2.addWeighted(image, 1 + amount, blurred, -amount, 0), CONFIG)
            assert wall_map.readable, (number, amount, wall_map.edge_share)
            if number in (5642, 6500):
                assert any(find_route(wall_map, dot, CONFIG) for dot in left), (number, amount)


def test_real_ledge_blocks_the_straight_line_and_has_a_way_around():
    path = ROOT / "frames" / "helltide_run_02" / "frames" / "frame_00010478.jpg"
    if not path.exists():
        pytest.skip("recorded frame unavailable")
    wall_map = read_walls(cv2.imread(str(path)), CONFIG)
    goal = (-40, -26)
    assert wall_map.readable
    assert not straight_line_clear(wall_map, goal, CONFIG)
    route = find_route(wall_map, goal, CONFIG)
    assert route is not None and route.length > 1.5 * math.hypot(*goal)
