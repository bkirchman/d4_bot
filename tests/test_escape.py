"""Trail, escape, trap zones, long detours and stall screenshots of WallRouter."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from framework.interfaces import StampedFrame

from d4_bot import wall_router
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsResult
from d4_bot.minimap_walls import read_walls
from d4_bot.state import GameState
from test_wall_router import (CONFIG, ROOT, SERVICES, WALLED, Rigged, events, minimap, router_with_log, state,
                              stick)


OPEN = minimap()
WEST_TRAIL = [[float(x), 0.0] for x in range(-96, 1, 8)]  # oldest first


def scripted_shifts(monkeypatch, step):
    """Each scroll sample moves the map by step; the readings restart when the router takes a new keyframe."""
    reading = [0.0, 0.0]

    def shift(previous, current, config):
        if math.hypot(*reading) > config.router.rekey_px:
            reading[:] = 0.0, 0.0
        reading[0] += step[0]
        reading[1] += step[1]
        return reading[0], reading[1], 1.0

    monkeypatch.setattr(wall_router, "minimap_shift", shift)


def escaping_router(image=OPEN):
    router, log = router_with_log()
    frame = StampedFrame(0, 0.0, image)
    router.observe(frame, True)
    router._trail = [list(point) for point in WEST_TRAIL]
    assert router.start_escape(frame, 0.0)
    return router, log


def steer(router, i, timestamp, image=OPEN):
    return router.steering(StampedFrame(i, timestamp, image), state(i), timestamp)


def test_trail_follows_the_scroll_and_is_emptied(monkeypatch):
    router, _ = router_with_log()
    router.observe(StampedFrame(0, 0.0, OPEN), True)
    assert router.trail == ((0, 0),)
    scripted_shifts(monkeypatch, (5.0, 0.0))
    for i in (1, 2, 3):
        router.observe(StampedFrame(6 * i, i / 10, OPEN), True)
    assert router.trail == ((15, 0), (5, 0))  # a point every 8 px walked, carried with the map
    router.clear("town")
    assert not router.trail

    router.observe(StampedFrame(30, 1.0, OPEN), True)
    monkeypatch.setattr(wall_router, "minimap_shift", lambda *args: (0.0, 0.0, 0.0))
    for i in (6, 7, 8):
        router.observe(StampedFrame(6 * i, i / 5, OPEN), True)
    assert not router.trail


def test_four_stalls_nearby_start_an_escape_along_the_trail():
    rig = Rigged()
    rig.tick(moving=True)
    rig.router._trail = [list(point) for point in WEST_TRAIL]
    rig.until(lambda: rig.router.escaping, limit=300)
    assert len(events(rig.log, "wall_spot")) == CONFIG.router.escape_after_stalls
    assert events(rig.log, "wall_spot")[-1]["stalls_nearby"] == 4
    assert events(rig.log, "escape_start") and not rig.router.active
    assert stick(rig.tick())[0] < -90  # learned spots and walls do not block the way back


@pytest.mark.parametrize("step, seconds", [((20.0, 0.0), 1.0), ((0.0, 0.0), 30.0)])
def test_stalls_spread_out_or_old_are_not_a_trap(monkeypatch, step, seconds):
    router, _ = router_with_log()
    scripted_shifts(monkeypatch, (step[0] / 2, step[1] / 2))
    router.settings = replace(CONFIG.router, max_step_px=40)
    for i in range(4):
        for sample in (0, 1):
            frame_id = 12 * i + 6 * sample
            router.observe(StampedFrame(frame_id, i * seconds + sample / 100, OPEN), True)
        router.add_spot((1, 0))
    assert not router.trapped(3 * seconds + 0.01)


def test_escape_pauses_for_a_fight_and_fails_on_time():
    router, log = escaping_router()
    assert steer(router, 1, 1.0).x == pytest.approx(-1)
    router.pause_escape()
    assert steer(router, 2, 101.0) is not None and router.escaping
    assert steer(router, 3, 101.0 + CONFIG.router.escape_max_seconds) is None
    end, = events(log, "escape_end")
    assert end["reason"] == "escape_failed"
    assert not router.start_escape(StampedFrame(4, 130.0, OPEN), 130.0)
    router._trail = [list(point) for point in WEST_TRAIL]
    assert router.start_escape(StampedFrame(5, 160.0, OPEN), 160.0)


def test_escape_fails_after_stalls_and_needs_a_trail():
    router, log = escaping_router()
    assert [router.escape_stalled(1.0) for _ in range(3)] == [False, False, True]
    assert events(log, "escape_end")[0]["reason"] == "escape_failed"

    router, _ = router_with_log()
    router.observe(StampedFrame(0, 0.0, OPEN), True)
    router._trail = [[-8.0, 0.0], [0.0, 0.0]]
    assert not router.start_escape(StampedFrame(0, 0.0, OPEN), 0.0)


def test_escape_ends_as_escaped_far_from_the_trap(monkeypatch):
    router, log = escaping_router()
    scripted_shifts(monkeypatch, (10.0, 0.0))  # walking west scrolls the map east
    for i in range(1, 9):
        steering = steer(router, i, i / 10)
    assert steering is None and not router.escaping
    assert events(log, "escape_end")[0]["reason"] == "escaped"
    assert not router.trapped(1.0)
    assert router.trail[-1] == (0, 0)  # only what was not retraced is kept


def test_dots_behind_a_trap_are_skipped_until_it_expires():
    router, _ = escaping_router()
    router._trap[:] = 40.0, 0.0
    router.end_escape("escaped", 1.0)
    rig = Rigged(OPEN)
    rig.mode.router = router
    behind_and_open = state(1, (60, 0), (0, 70))
    target = rig.mode._target(behind_and_open, 1.0)
    assert (target.dx, target.dy) == (0, 70)
    frame = StampedFrame(1, 1.0, OPEN)
    assert [(dot.dx, dot.dy) for dot in router.target_dots(frame, behind_and_open)] == [(0, 70)]
    assert router.start(frame, state(1), 1.0, goal=(90.0, 0.0))
    assert router._path.remaining() > 95  # the zone is a wall
    assert rig.mode._target(state(1, (60, 0)), 1.0) is None

    router.observe(StampedFrame(600, 1.0 + CONFIG.router.trap_seconds, OPEN), True)
    assert not router.trap_blocks((60, 0))


def test_a_long_detour_survives_its_dot_and_a_short_one_ends():
    for distance, survives in ((80, True), (50, False)):
        router, log = router_with_log()
        frame = StampedFrame(0, 0.0, OPEN)
        router.observe(frame, True)
        assert router.start(frame, state(0, (0, distance)), 0.0)
        assert (steer(router, 1, 0.1) is not None) == survives
        assert router.active == survives
        if not survives:
            assert events(log, "route_end")[0]["reason"] == "dot_gone"


def test_a_goal_scrolled_out_of_the_minimap_still_steers(monkeypatch):
    router, _ = router_with_log()
    frame = StampedFrame(0, 0.0, OPEN)
    router.observe(frame, True)
    assert router.start(frame, state(0, (0, 100)), 0.0)
    scripted_shifts(monkeypatch, (0.0, 10.0))  # walking away from it
    for i in range(1, 4):
        steering = steer(router, i, i / 10)
    assert router.goal == (0, 130) and router.goal[1] > CONFIG.roi[3] / 2
    assert steering.y > 0.9


def test_stall_screenshots_are_spaced_and_capped(tmp_path, monkeypatch):
    router, _ = router_with_log()
    router.stuck_dir = tmp_path / "stuck"
    router.settings = replace(CONFIG.router, max_stuck_images=3)
    for i, timestamp in enumerate((0.0, 1.0, 6.0)):
        router.observe(StampedFrame(i, timestamp, WALLED), True)
        router.add_spot((1, 0))
    router._trail = [list(point) for point in WEST_TRAIL]
    assert router.start_escape(StampedFrame(3, 7.0, WALLED), 7.0)
    router.observe(StampedFrame(4, 20.0, WALLED), True)
    router.add_spot((1, 0))
    assert sorted(path.name for path in router.stuck_dir.iterdir()) == [
        "escape_00000003.jpg", "stall_00000000.jpg", "stall_00000002.jpg"]
    assert cv2.imread(str(router.stuck_dir / "stall_00000000.jpg")).shape == WALLED.shape

    def fail(*args):
        raise OSError("disk full")

    router.settings = CONFIG.router
    monkeypatch.setattr(wall_router.cv2, "imwrite", fail)
    router.observe(StampedFrame(5, 40.0, WALLED), True)
    router.add_spot((1, 0))


@pytest.mark.slow
def test_recorded_trap_is_escaped_over_floor():
    run = ROOT / "frames" / "helltide_run_04"
    paths = {number: run / "frames" / f"frame_{number:08d}.jpg" for number in range(20, 5643, 6)}
    if not (run / "farm.jsonl").exists() or not paths[20].exists() or not paths[5642].exists():
        pytest.skip("recorded frames unavailable")
    logged = [json.loads(line) for line in (run / "farm.jsonl").read_text(encoding="utf-8").splitlines()]
    stalls = {event["frame_id"]: event["direction"] for event in logged if event["event"] == "wall_spot"}
    times = sorted({(event["frame_id"], event["timestamp"])
                    for event in logged if {"frame_id", "timestamp"} <= event.keys()})
    router, _ = router_with_log()
    for number in sorted(set(paths) | {number for number in stalls if number <= 5642}):
        image = cv2.imread(str(run / "frames" / f"frame_{number:08d}.jpg"))
        frame = StampedFrame(number, float(np.interp(number, *zip(*times))), image)
        router.observe(frame, True)
        if number in stalls:
            router.add_spot(tuple(stalls[number]))
    assert router.trapped(frame.timestamp)
    assert router.start_escape(frame, frame.timestamp)

    walls = read_walls(frame.frame, CONFIG)
    used = []
    for x, y in router._escape.points:
        used.append((x, y))
        if math.hypot(x, y) >= CONFIG.router.escape_distance_px:
            break
    on_wall = [(round(x), round(y)) for x, y in used
               if walls.wall[round(walls.origin[1] + y), round(walls.origin[0] + x)]]
    assert not on_wall, f"{len(on_wall)} of {len(used)}: {on_wall}"
