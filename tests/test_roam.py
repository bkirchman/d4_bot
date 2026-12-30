from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from framework.interfaces import StampedFrame

from d4_bot.minimap_walls import pale_floor, reachable_floor, read_walls
from d4_bot.wall_router import WallRouter
from test_wall_router import CONFIG, ROOT, Rigged, events, router_with_log, stick


X, Y, WIDTH, HEIGHT = CONFIG.roi
ORIGIN = (WIDTH // 2, HEIGHT // 2)
WEST = (-145, -12, 0, 12)  # reaches the minimap edge
DEAD_END = ((0, -12, 90, 12), (66, -12, 90, 70), (-100, 46, 90, 70))  # longer, ends inside the minimap


def carved(*floor, pale=()):
    """A minimap of walls with these floor rects, as offsets from the player; pale ones are outside the Helltide."""
    noise = np.random.default_rng(3).random((HEIGHT, WIDTH)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 3)
    noise = (noise - noise.mean()) / noise.std()
    inside = np.zeros((HEIGHT, WIDTH), bool)
    redness = np.full((HEIGHT, WIDTH), 36.0)
    for rects, red in ((floor, 36), (pale, 12)):
        for x0, y0, x1, y1 in rects:
            area = (slice(max(ORIGIN[1] + y0, 0), ORIGIN[1] + y1 + 1),
                    slice(max(ORIGIN[0] + x0, 0), ORIGIN[0] + x1 + 1))
            inside[area], redness[area] = True, red
    green = 170 + 6 * noise - np.where(inside, 0, 80)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[Y:Y + HEIGHT, X:X + WIDTH] = np.clip(
        np.dstack((green - 10, green, green + redness)), 0, 255).astype(np.uint8)
    return frame


def roam(image, trail=()):
    router, log = router_with_log()
    frame = StampedFrame(0, 0.0, image)
    router.observe(frame, True)
    router._trail.extend([float(x), float(y)] for x, y in trail)
    started = router.start_roam(frame, 0.0)
    return router, log, frame, started


def test_a_border_exit_wins_over_a_longer_dead_end():
    router, log, _, started = roam(carved(WEST, *DEAD_END))
    assert started
    x, y = router.roam_goal
    assert x < -130 and abs(y) <= 12
    assert events(log, "roam_start")[0]["border"] is True

    router, log, _, started = roam(carved((-60, -12, 0, 12), *DEAD_END))
    assert started
    x, y = router.roam_goal
    assert x < -80 and y > 40
    assert events(log, "roam_start")[0]["border"] is False


def test_the_recent_trail_is_avoided():
    image = carved((-145, -12, 145, 12))
    east = roam(image, trail=[(-x, 0) for x in range(8, 146, 8)])[0].roam_goal
    west = roam(image, trail=[(x, 0) for x in range(8, 146, 8)])[0].roam_goal
    assert east[0] > 130 and west[0] < -130


def test_pale_floor_is_never_chosen():
    image = carved((-90, -12, 40, 12), pale=((41, -12, 145, 12),))
    walls = read_walls(image, CONFIG)
    assert walls.readable and not walls.wall[ORIGIN[1], ORIGIN[0] + 100]
    assert pale_floor(image, walls, CONFIG)[ORIGIN[1], ORIGIN[0] + 100]

    router, _, _, started = roam(image)
    assert started
    assert router.roam_goal[0] < -70
    assert all(x <= 42 for x, _ in router._roam_path.points)
    # Pale floor is off limits even when it is the only floor off the trail.
    router = roam(image, trail=[(x, 0) for x in range(-90, 41, 8)])[0]
    assert router.roam_goal[0] <= 42


def test_stalls_replan_then_give_the_goal_up():
    router, log, frame, _ = roam(carved((-145, -12, 145, 12)))
    first = router.roam_goal
    for _ in range(router.settings.route_max_stalls - 1):
        assert not router.roam_stalled(frame, 1.0)
    assert router.roam_stalled(frame, 1.0)
    assert events(log, "roam_end")[0]["reason"] == "max_stalls"
    assert router.start_roam(frame, 1.0)
    assert math.dist(first, router.roam_goal) > 100


def test_pursuit_roams_after_a_while_with_no_target_and_a_new_dot_ends_it():
    rig = Rigged(image=carved(WEST, *DEAD_END), dots=())
    delay = round(rig.router.settings.roam_after_seconds * 60)
    for _ in range(delay):
        rig.tick()
    assert not rig.router.roaming
    rig.until(lambda: rig.router.roaming)
    for _ in range(10):
        action = rig.tick(moving=True)
        if action is not None:
            break
    assert stick(action)[0] < -90 and rig.mode.walking_no_target

    rig.dots = ((40, 0),)
    rig.tick(moving=True)
    assert not rig.router.roaming and not rig.mode.walking_no_target
    assert [event["reason"] for event in events(rig.log, "roam_end")] == ["target"]


def test_an_unreadable_map_keeps_walking_the_last_direction():
    rig = Rigged(dots=((60, 0),))
    rig.tick(moving=True)
    rig.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rig.dots, rig.router.roam_requested = (), True
    actions = [rig.tick(moving=True) for _ in range(30)]
    assert not rig.router.roaming and not events(rig.log, "roam_start")
    assert {stick(action) for action in actions if action is not None} == {(100, 0)}


@pytest.mark.parametrize("run", ["helltide_run_07", "helltide_run_08"])
def test_roam_goals_on_recorded_stalls_are_reachable_helltide_floor(run):
    paths = sorted((ROOT / "frames" / run / "stuck").glob("*.jpg"))
    if not paths:
        pytest.skip(f"{run} frames missing")
    output = ROOT / "frames" / "_logs" / "roam"
    output.mkdir(parents=True, exist_ok=True)
    started = 0
    for path in paths:
        image = cv2.imread(str(path))
        router = WallRouter(CONFIG, 30, ("red",))
        frame = StampedFrame(0, 0.0, image)
        router.observe(frame, True)
        if not router.start_roam(frame, 0.0):
            continue
        started += 1
        walls = read_walls(image, CONFIG)
        pale = pale_floor(image, walls, CONFIG)
        floor = replace(walls, wall=walls.wall | pale)
        offsets, _ = reachable_floor(floor, CONFIG)
        goal = router.roam_goal
        assert np.min(np.hypot(*(offsets - goal).T)) < 1
        for x, y in (goal, *router._roam_path.points[1:]):
            assert not floor.wall[round(ORIGIN[1] + y), round(ORIGIN[0] + x)]

        drawing = image[Y:Y + HEIGHT, X:X + WIDTH].copy()
        drawing[pale & ~walls.wall] = drawing[pale & ~walls.wall] // 2 + np.array((128, 128, 0), np.uint8)
        points = np.array([(ORIGIN[0] + x, ORIGIN[1] + y) for x, y in router._roam_path.points], np.int32)
        cv2.polylines(drawing, [points], False, (0, 255, 0), 1)
        cv2.circle(drawing, tuple(int(value) for value in points[-1]), 4, (0, 255, 0), -1)
        cv2.imwrite(str(output / f"{run}_{path.stem}.png"),
                    cv2.resize(drawing, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    assert started
