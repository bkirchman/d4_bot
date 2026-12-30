from __future__ import annotations

import io
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import StampedFrame

from d4_bot import wall_router
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, DotBlob, MinimapEnemyDotsResult
from d4_bot.minimap_walls_config import load_minimap_walls_config
from d4_bot.processors.pursue import PursueMode
from d4_bot.state import GameState
from d4_bot.wall_router import WallRouter
from test_helltide_farm import Rig
from test_navigation_arrival import _make_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_minimap_walls_config(ROOT / "configs")
SERVICES = {"capture": SimpleNamespace(fps=60.0)}
EAST_GAP_BELOW = (20, -90, 26, 14)  # wall east of the player with the way round to the south


def minimap(*rects, faint=False, scroll=(0, 0)):
    """A 1080p frame whose minimap shows textured floor and dark walls, given as offsets from the player."""
    x, y, width, height = CONFIG.roi
    noise = np.random.default_rng(3).random((height + 100, width + 100)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 3)
    noise = (noise - noise.mean()) / noise.std()
    if faint:
        ground = 120 + 12 * noise
    else:
        ground = 170 + 6 * noise
        for x0, y0, x1, y1 in rects:
            ox, oy = 50 + width // 2, 50 + height // 2
            ground[oy + y0:oy + y1 + 1, ox + x0:ox + x1 + 1] -= 80  # darker walls would read as icon outlines
    ground = np.roll(ground, (scroll[1], scroll[0]), axis=(0, 1))[50:50 + height, 50:50 + width]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[y:y + height, x:x + width] = cv2.cvtColor(np.clip(ground, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return frame


WALLED = minimap(EAST_GAP_BELOW)


def state(frame_id, *dots, moving=False, **values):
    blobs = tuple(sorted((DotBlob(float(dx), float(dy), 10, 1, "red") for dx, dy in dots),
                         key=lambda dot: math.hypot(dot.dx, dot.dy)))
    cluster = (ClusterBearing(blobs[0].dx, blobs[0].dy, math.hypot(blobs[0].dx, blobs[0].dy), 1)
               if blobs else None)
    result = MinimapEnemyDotsResult(len(blobs), 0, False, {}, dots=blobs, bearing_radius_px=140,
                                    by_band={"red": BandSummary(len(blobs), 0, cluster)})
    return GameState(frame_id, frame_id / 60, moving, frame_id, character_moving_raw=moving,
                     minimap_enemy_dots=result, enemy_nearby_frame_id=frame_id, **values)


def router_with_log():
    log = io.StringIO()
    return WallRouter(CONFIG, 30, ("red",), log), log


def events(log, name):
    return [entry for line in log.getvalue().splitlines() if (entry := json.loads(line))["event"] == name]


class Rigged:
    """PursueMode plus router over one minimap image."""

    def __init__(self, image=WALLED, dots=((60, 0),), budget=20):
        config = {**_make_config(), "emission_interval_ms": 1, "stuck_window_ticks": 2,
                  "stuck_event_budget": budget, "recovery_reverse_ticks": 4,
                  "recovery_interact_press_count": 2, "recovery_interact_press_interval_ticks": 2,
                  "recovery_reapproach_ticks": 3}
        self.commands = CommandRegistry()
        self.commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
        self.commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
        self.config = config
        self.router, self.log = router_with_log()
        self.image, self.dots, self.i = image, dots, -1
        self.mode = self.new_mode()

    def new_mode(self):
        return PursueMode(self.commands, 0, self.config, 30, stall_exclusion_seconds=20,
                          stall_exclusion_degrees=45, router=self.router, keep_walking=True)

    def tick(self, moving=False, **values):
        self.i += 1
        frame = StampedFrame(self.i, self.i / 60, self.image)
        self.router.observe(frame, True)
        return self.mode.step(frame, state(self.i, *self.dots, moving=moving, **values), SERVICES)

    def until(self, condition, limit=60):
        for _ in range(limit):
            action = self.tick()
            if condition():
                return action
        pytest.fail("condition not reached")


def stick(action):
    return action.payload["move_x"], action.payload["move_y"]


def test_pursuit_stays_straight_until_a_stall_then_routes_to_the_goal():
    rig = Rigged()
    assert stick(rig.tick(moving=True)) == (100, 0)
    assert not rig.router.active and not events(rig.log, "route_start")

    rig.until(lambda: rig.router.active)
    assert rig.mode._driver.active_recovery is None
    x, y = stick(rig.tick())
    assert y > 30
    start, = events(rig.log, "route_start")
    assert start["readable"] and start["spots"] == 3 and start["length"] > start["straight"]

    rig.dots = ((-10, 25),)
    rig.router._goal = (-10.0, 25.0)
    rig.tick(moving=True)
    assert not rig.router.active
    assert events(rig.log, "route_end")[0]["reason"] == "reached"


def test_stalls_on_a_route_replan_then_exclude_the_bearing():
    rig = Rigged()
    rig.router.settings = replace(CONFIG.router, route_max_stalls=2)
    rig.until(lambda: rig.router.active)
    rig.until(lambda: len(rig.router.spots) == 6)
    assert rig.router.active and len(events(rig.log, "route_start")) == 1

    rig.until(lambda: not rig.router.active, limit=200)
    assert events(rig.log, "route_end")[0]["reason"] == "max_stalls"
    assert rig.mode.pursuit_exclusions == 1 and rig.mode.stuck_event_count == 0


def test_no_route_falls_back_to_recovery():
    rig = Rigged(minimap((20, -105, 26, 104)))
    rig.until(lambda: rig.mode._driver.active_recovery is not None)
    assert not rig.router.active and rig.mode.stuck_event_count == 1


def test_unreadable_map_still_detours_around_learned_spots():
    rig = Rigged(minimap(faint=True))
    rig.until(lambda: rig.router.active)
    assert not events(rig.log, "route_start")[0]["readable"]
    assert stick(rig.tick())[1] != 0


def test_straight_line_across_a_learned_spot_routes_at_once():
    rig = Rigged()
    rig.tick(moving=True)
    rig.router.add_spot((1, 0))
    assert abs(stick(rig.tick(moving=True))[1]) > 30
    assert rig.router.active and rig.mode.stuck_event_count == 0


def test_router_and_its_spots_survive_a_child_restart():
    rig = Rigged()
    rig.until(lambda: rig.router.active)
    spots = rig.router.spots
    rig.mode = rig.new_mode()
    assert rig.router.spots == spots and not rig.router.active
    assert events(rig.log, "route_end")[-1]["reason"] == "restart"
    rig.tick(moving=True)
    assert rig.router.active


def test_stalled_fight_routes_only_when_the_line_is_blocked():
    rig = Rigged()
    rig.tick(moving=True)
    rig.mode.suspend()
    rig.mode.note_stall((60, 0), 0.0)
    rig.mode.resume()
    rig.tick(moving=True)
    assert rig.router.active and rig.mode.pursuit_exclusions == 0

    clear = Rigged(minimap())
    clear.tick(moving=True)
    clear.mode.note_stall((60, 0), 0.0)
    clear.tick(moving=True)
    assert not clear.router.active and clear.mode.pursuit_exclusions == 1


def test_no_engagement_through_a_wall_while_routing():
    rig = Rigged()
    rig.until(lambda: rig.router.active)
    behind, clear = state(rig.i, (36, 0)), state(rig.i, (36, 0), (0, 35))
    assert not rig.mode.allows_engagement(behind, 0)
    assert rig.mode.allows_engagement(clear, 0)
    assert rig.mode.allows_engagement(replace(behind, enemy_present=True), 0)
    assert rig.mode.allows_engagement(replace(behind, health_status="LOW"), 0)


def test_budget_resets_after_progress_from_the_stall(monkeypatch):
    rig = Rigged()
    rig.until(lambda: rig.router.active)
    assert rig.mode.stuck_event_count == 1
    shifts = iter((-10, -20, -30))
    monkeypatch.setattr(wall_router, "minimap_shift", lambda *args: (next(shifts), 0.0, 1.0))
    for _ in range(3):
        rig.i += CONFIG.router.scroll_every_frames - 1
        rig.tick(moving=True)
    assert rig.mode.stuck_event_count == 0


def test_goal_stays_on_its_dot_and_moves_with_it():
    router, log = router_with_log()
    frame = StampedFrame(0, 0.0, minimap())
    router.observe(frame, True)
    assert router.start(frame, state(0, (0, 60), (62, 0)), 0.0)
    assert router.goal == (0, 60)
    router.steering(frame, state(1, (0, 66), (55, 0)), 0.1)
    assert router.goal == (0, 66)
    assert router.steering(frame, state(2, (55, 0)), 0.2) is None
    assert events(log, "route_end")[0]["reason"] == "dot_gone"

    assert router.start(frame, state(3, (55, 0)), 1.0)
    assert router.steering(frame, state(4, (55, 0)), 1.0 + CONFIG.router.route_max_seconds) is None
    assert events(log, "route_end")[1]["reason"] == "timeout"


def test_spots_move_with_the_scroll_and_are_forgotten():
    router, _ = router_with_log()
    router.observe(StampedFrame(0, 0.0, WALLED), True)
    router.add_spot((1, 0))
    before = router.spots
    router.observe(StampedFrame(6, 0.1, minimap(EAST_GAP_BELOW, scroll=(-5, 3))), True)
    for (x, y, _), (old_x, old_y, _) in zip(router.spots, before):
        assert (x - old_x, y - old_y) == pytest.approx((-5, 3), abs=0.5)

    router.observe(StampedFrame(7, 200.0, WALLED), True)
    assert not router.spots


@pytest.mark.parametrize("bad", [(0.0, 0.0, 0.1), (40.0, 0.0, 1.0)])
def test_only_repeated_bad_scroll_readings_clear(monkeypatch, bad):
    router, _ = router_with_log()
    frame = StampedFrame(0, 0.0, WALLED)
    router.observe(frame, True)
    router.add_spot((1, 0))
    assert router.start(frame, state(0, (60, 0)), 0.0)
    spots, goal = router.spots, router.goal
    readings = iter((bad, bad, (-5.0, 0.0, 1.0), bad, bad, bad))
    monkeypatch.setattr(wall_router, "minimap_shift", lambda *args: next(readings))

    def sample(index):
        router.observe(StampedFrame(6 * index, index / 10, WALLED), True)

    sample(1)
    sample(2)
    assert router.spots == spots and router.goal == goal
    sample(3)
    assert router.goal == (goal[0] - 5, goal[1])
    assert [x for x, _, _ in router.spots] == [x - 5 for x, _, _ in spots]
    sample(4)
    sample(5)
    assert router.spots and router.active
    sample(6)
    assert not router.spots and not router.active


def test_losing_the_scroll_inside_steering_ends_the_route(monkeypatch):
    router, log = router_with_log()
    frame = StampedFrame(0, 0.0, WALLED)
    router.observe(frame, True)
    router.add_spot((1, 0))
    assert router.start(frame, state(0, (60, 0)), 0.0)
    monkeypatch.setattr(wall_router, "minimap_shift", lambda *args: (0.0, 0.0, 0.0))
    steering = [router.steering(StampedFrame(i, i / 60, WALLED), state(i, (60, 0)), i / 60) for i in (1, 2, 3)]
    assert steering[0] is not None and steering[2] is None
    assert events(log, "route_end")[0]["reason"] == "lost_scroll"


def test_losing_the_scroll_mid_tick_with_no_dots_sends_nothing(monkeypatch):
    rig = Rigged()
    rig.until(lambda: rig.router.active)
    monkeypatch.setattr(wall_router, "minimap_shift", lambda *args: (0.0, 0.0, 0.0))
    for _ in range(2):
        rig.i += 1
        rig.router.steering(StampedFrame(rig.i, rig.i / 60, rig.image), state(rig.i, *rig.dots), rig.i / 60)
    rig.i += 1
    action = rig.mode.step(StampedFrame(rig.i, rig.i / 60, rig.image), state(rig.i, moving=True), SERVICES)
    assert action is None and not rig.router.active
    assert events(rig.log, "route_end")[0]["reason"] == "lost_scroll"


def test_only_the_newest_stalls_spots_are_remembered():
    router, _ = router_with_log()
    router.observe(StampedFrame(0, 0.0, WALLED), True)
    for direction in ((1, 0), (0, 1), (-1, 0)):
        router.add_spot(direction)
    assert len(router.spots) == 9
    router.add_spot((0, -1))
    assert len(router.spots) == 9
    assert not any(x > 3 and abs(y) <= 5 for x, y, _ in router.spots)


def test_old_spots_that_seal_the_player_in_do_not_stop_a_route():
    router, log = router_with_log()
    frame = StampedFrame(0, 0.0, minimap())
    router.observe(frame, True)
    for direction in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        router.add_spot(direction)
    router.settings = replace(CONFIG.router, max_spot_stalls=10)
    # A ring of old spots, with the newest stall pushing west.
    router._spots = [[14 * math.cos(angle), 14 * math.sin(angle), 6, 0.0, 1]
                     for angle in np.linspace(0, 2 * math.pi, 24)]
    router.add_spot((-1, 0))
    assert router.start(frame, state(0, (60, 0)), 0.0)
    assert router.steering(frame, state(1, (60, 0)), 0.1) is not None
    assert events(log, "route_start")[0]["edge_share"] >= 0


def test_route_images_are_capped_and_a_failed_save_is_ignored(tmp_path, monkeypatch):
    router, log = router_with_log()
    router.image_dir = tmp_path / "minimap"
    router.settings = replace(CONFIG.router, max_route_images=2)
    for i in range(3):
        frame = StampedFrame(i, i / 60, WALLED)
        router.observe(frame, True)
        assert router.start(frame, state(i, (60, 0)), i / 60)
    saved = sorted(router.image_dir.iterdir())
    assert [path.name for path in saved] == ["route_00000000.png", "route_00000001.png"]
    x, y, width, height = CONFIG.roi
    assert np.array_equal(cv2.imread(str(saved[0])), WALLED[y:y + height, x:x + width])
    router.end_route("test", 1.0)
    assert events(log, "route_end")[0]["readable"] and "edge_share" in events(log, "route_end")[0]

    def fail(*args):
        raise OSError("disk full")

    router.settings = CONFIG.router
    monkeypatch.setattr(wall_router.cv2, "imwrite", fail)
    assert router.start(StampedFrame(3, 0.1, WALLED), state(3, (60, 0)), 0.1)


def test_leaving_the_world_clears_at_once():
    router, _ = router_with_log()
    router.observe(StampedFrame(0, 0.0, WALLED), True)
    router.add_spot((1, 0))
    router.observe(StampedFrame(1, 0.1, WALLED), False)
    assert not router.spots


def test_a_near_goal_is_reached_only_with_a_clear_line():
    dot = state(1, (28, 0))
    for image, active in ((minimap((12, -90, 19, 14)), True), (minimap(), False)):
        router, log = router_with_log()
        frame = StampedFrame(0, 0.0, image)
        router.observe(frame, True)
        assert router.start(frame, state(0, (60, 0)), 0.0)
        router._goal = (28.0, 0.0)
        assert (router.steering(frame, dot, 0.1) is not None) == active
        assert router.active == active
        if not active:
            assert events(log, "route_end")[0]["reason"] == "reached"


def test_stalled_fight_routes_to_a_blocked_dot_inside_the_stop_radius():
    for image, routed in ((minimap((12, -90, 19, 14)), True), (minimap(), False)):
        rig = Rigged(image, dots=((28, 0),))
        rig.tick(moving=True)
        rig.mode.note_stall((28, 0), 0.0)
        rig.tick(moving=True)
        assert rig.router.active == routed
        assert rig.mode.pursuit_exclusions == (0 if routed else 1)


def test_farm_observes_every_frame_and_clears_on_death_left_world_and_town():
    calls = []

    class Router:
        def observe(self, frame, in_world):
            calls.append(("observe", in_world))

        def clear(self, reason):
            calls.append(("clear", reason))

    def rig_with_router(**kwargs):
        rig = Rig(**kwargs)
        rig.processor.router = Router()
        return rig

    rig = rig_with_router()
    rig.until(lambda: rig.processor.state == "FARM" and len(calls) >= 3)
    assert calls == [("observe", True)] * len(calls)
    rig.updater.mode = "DEATH"
    rig.tick()
    assert ("clear", "death") in calls and ("observe", False) in calls

    rig = rig_with_router()
    rig.tick()
    rig.tick()
    rig.fields[-1].terminal_status = "left_world"
    rig.until(lambda: ("clear", "left_world") in calls)

    rig = rig_with_router(time_cap_seconds=1)
    rig.until(lambda: rig.processor.outcome == "time_cap")
    assert ("clear", "town") in calls
