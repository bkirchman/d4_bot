from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import StampedFrame
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, MinimapEnemyDotsResult
from d4_bot.processors.pursue import PursueMode
from d4_bot.recovery import StuckMonitor
from d4_bot.state import GameState
from test_navigation_arrival import _make_config


SERVICES = {"capture": SimpleNamespace(fps=60.0)}


def _mode(latency: int = 0, **overrides: object) -> PursueMode:
    config = {**_make_config(), "emission_interval_ms": 1, "stuck_window_ticks": 2,
              "stuck_event_budget": 4, "recovery_reverse_ticks": 4,
              "recovery_interact_press_count": 2, "recovery_interact_press_interval_ticks": 2,
              "recovery_reapproach_ticks": 3, **overrides}
    commands = CommandRegistry()
    commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
    commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
    return PursueMode(commands, latency, config, 30)


def _state(frame_id: int, x: float | None = None, y: float = 0, *, band: str = "red",
           moving: bool = True, read_id: int | None = None) -> GameState:
    dots = None
    if x is not None:
        distance = (x * x + y * y) ** 0.5
        cluster = ClusterBearing(x, y, distance, 1)
        dots = MinimapEnemyDotsResult(1, 0, False, {}, by_band={band: BandSummary(1, 0, cluster)})
    return GameState(frame_id, frame_id / 60, moving, frame_id, character_moving_raw=moving,
                     minimap_enemy_dots=dots, enemy_nearby_frame_id=frame_id if read_id is None else read_id)


def _tick(mode: PursueMode, frame_id: int, state: GameState):
    return mode.step(StampedFrame(frame_id, frame_id / 60, None), state, SERVICES)


def test_stuck_monitor_guide_override_preserves_default() -> None:
    config = _make_config()
    config["stuck_window_ticks"] = 1
    kwargs = dict(recovery_reverse_ticks=30, recovery_interact_press_count=6, recovery_interact_press_interval_ticks=5)
    state = _state(0, moving=False)
    assert StuckMonitor(0, config, **kwargs).update(state) is None
    directive = StuckMonitor(0, config, **kwargs).update(state, guide_visible=True)
    assert directive is not None and directive.rung == 1
    assert StuckMonitor(0, config, **kwargs).update(state, guide_visible=False) is None


def test_clear_wall_budget_excludes_eight_then_stops(monkeypatch) -> None:
    mode = _mode()
    mode.max_wall_exclusions = 8
    mode._stall_exclusion_seconds = 60
    mode._stall_exclusion_degrees = 45
    monkeypatch.setattr(mode._driver, "tick_recovery",
                        lambda *args, **kwargs: (None, "stuck_unrecoverable", False, False))
    for i in range(9):
        mode._exclusion_until = None
        _tick(mode, i, _state(i, 50, moving=False))
        if i < 8:
            assert not mode.is_terminal and mode.wall_exclusions == i + 1
            assert mode.stuck_event_count == 0
    assert mode.terminal_status == "stuck_unrecoverable"


@pytest.mark.parametrize("x,y,axis,value", [(50, 0, "move_x", 100), (0, -50, "move_y", -100),
                                            (0, 50, "move_y", 100)])
def test_red_direction_controls_stick(x: int, y: int, axis: str, value: int) -> None:
    mode = _mode()
    action = _tick(mode, 0, _state(0, x, y))
    assert action is not None and action.payload[axis] == value
    assert mode.last_bearing == (x, y, 50)
    assert mode.bursts_sent == 1


def test_seed_walk_uses_red_stick_conversion_and_yields_to_red() -> None:
    seeded, red = _mode(), _mode()
    seeded.set_seed((13.0, -73.0))
    walk = _tick(seeded, 0, _state(0))
    chase = _tick(red, 0, _state(0, 13.0, -73.0))
    assert walk is not None and chase is not None
    assert (walk.payload["move_x"], walk.payload["move_y"]) == (chase.payload["move_x"], chase.payload["move_y"]) == (18, -98)
    action = _tick(seeded, 1, _state(1, 50))
    assert action is not None and (action.payload["move_x"], action.payload["move_y"]) == (100, 0)
    seeded.set_seed(None)
    assert _tick(seeded, 2, _state(2)) is None
    with pytest.raises(ValueError):
        seeded.set_seed((0, 0))


def test_seed_walk_runs_existing_stuck_recovery() -> None:
    mode = _mode()
    mode.set_seed((0.0, -1.0))
    for i in range(12):
        _tick(mode, i, _state(i, moving=False))
    assert mode.stuck_event_count > 0


def test_missing_or_orange_or_close_target_stands() -> None:
    mode = _mode()
    state = _state(0, 50, band="orange")
    assert _tick(mode, 0, state) is None
    assert _tick(mode, 1, _state(1)) is None
    assert _tick(mode, 2, _state(2, 30)) is None
    no_cluster = MinimapEnemyDotsResult(0, 0, False, {}, by_band={"red": BandSummary(0, 0, None)})
    assert _tick(mode, 3, replace(_state(3), minimap_enemy_dots=no_cluster)) is None
    assert not mode.pursuing


def test_stale_frames_never_reuse_direction() -> None:
    mode = _mode(latency=2)
    assert _tick(mode, 0, _state(0, 50)) is not None
    assert _tick(mode, 1, _state(1, 50, read_id=2)) is None
    assert _tick(mode, 2, _state(2, 50, read_id=2)) is None
    assert _tick(mode, 3, _state(3, 50, read_id=3)) is not None


def test_missing_frame_id_does_not_steer() -> None:
    mode = _mode()
    state = replace(_state(0, 50), enemy_nearby_frame_id=None)
    assert _tick(mode, 0, state) is None
    assert mode.bursts_sent == 0


def test_standing_does_not_trigger_stuck() -> None:
    mode = _mode()
    for i in range(20):
        assert _tick(mode, i, _state(i, moving=False)) is None
    assert mode.stuck_event_count == 0


def test_recovery_continues_without_red_and_budget_terminates() -> None:
    mode = _mode()
    rungs = []
    disappeared = False
    for i in range(40):
        active = mode._driver.active_recovery
        if active is not None and active.directive.rung == 2 and not disappeared:
            action = _tick(mode, i, _state(i, moving=False))
            assert action is not None and action.payload["move_x"] == -100
            disappeared = True
        else:
            _tick(mode, i, _state(i, 50, moving=False))
        active = mode._driver.active_recovery
        if active is not None and (not rungs or rungs[-1] != active.directive.rung):
            rungs.append(active.directive.rung)
        if mode.is_terminal:
            break
    assert disappeared and rungs == [1, 2, 3]
    assert mode.terminal_status == "stuck_unrecoverable"
    assert mode.stuck_event_count == 4


def test_suspend_resume_clears_transient_recovery() -> None:
    mode = _mode()
    for i in range(10):
        _tick(mode, i, _state(i, 50, moving=False))
        if mode._driver.active_recovery is not None:
            break
    assert mode._driver.active_recovery is not None
    events = mode.stuck_event_count
    mode.suspend()
    with pytest.raises(RuntimeError, match="suspended"):
        _tick(mode, i + 1, _state(i + 1, 50))
    mode.resume()
    assert not mode.is_suspended and mode._driver.active_recovery is None
    assert mode.stuck_event_count == events


@pytest.mark.parametrize("key,value", [("stick_magnitude", 0), ("emission_interval_ms", 400),
                                        ("burst_duration_ms", 0), ("recovery_reapproach_ticks", 0),
                                        ("recovery_reverse_ticks", 0), ("stuck_window_ticks", 0),
                                        ("significant_direction_change_degrees", 181)])
def test_invalid_steering_config_rejected(key: str, value: int) -> None:
    with pytest.raises(ValueError):
        _mode(**{key: value})


def test_red_or_orange_nearest_and_exclusion():
    from d4_bot.detectors.minimap_enemy_dots import DotBlob
    mode = _mode()
    mode.target_bands = ("red", "orange")
    red = ClusterBearing(80, 0, 80, 1)
    orange = ClusterBearing(0, 50, 50, 1)
    dots = MinimapEnemyDotsResult(2, 0, False, {}, dots=(DotBlob(80, 0, 5, 1, "red"),
                                  DotBlob(0, 50, 5, 1, "orange")),
                                  by_band={"red": BandSummary(1, 0, red),
                                           "orange": BandSummary(1, 0, orange)}, bearing_radius_px=100)
    state = replace(_state(0), minimap_enemy_dots=dots)
    action = _tick(mode, 0, state)
    assert action.payload["move_y"] == 100
    mode._stall_exclusion_seconds, mode._stall_exclusion_degrees = 20, 45
    mode.note_stall((0, 1), 0)
    action = _tick(mode, 1, replace(state, frame_id=1, enemy_nearby_frame_id=1))
    assert action.payload["move_x"] == 100
    only_orange = replace(dots, dots=(dots.dots[1],))
    assert not mode.allows_engagement(replace(state, minimap_enemy_dots=only_orange), 1)


def test_keep_walking_away_from_exclusion_and_no_initial_direction():
    mode = _mode()
    mode.keep_walking = True
    mode._stall_exclusion_seconds, mode._stall_exclusion_degrees = 20, 45
    assert _tick(mode, 0, _state(0)) is None
    assert _tick(mode, 1, _state(1, 50)).payload["move_x"] == 100
    assert _tick(mode, 2, _state(2)).payload["move_x"] == 100
    mode.note_stall((1, 0), 0)
    assert _tick(mode, 3, _state(3)).payload["move_x"] == -100


def test_close_target_stops_ongoing_walking_recovery(monkeypatch):
    mode = _mode()
    mode.keep_walking = True
    monkeypatch.setattr(mode._driver, "active_recovery", object())
    assert _tick(mode, 0, _state(0, 20)) is None
    assert mode._driver.active_recovery is None


def test_walk_away_is_retained_and_used_for_next_stall(monkeypatch):
    mode = _mode()
    mode.keep_walking = True
    mode.max_wall_exclusions = 8
    mode._stall_exclusion_seconds, mode._stall_exclusion_degrees = 20, 45
    _tick(mode, 0, _state(0, 50))
    mode.note_stall((1, 0), 0)
    assert _tick(mode, 1, _state(1)).payload["move_x"] == -100
    assert mode.last_bearing[0] == pytest.approx(-1)
    mode._exclusion_until = 0
    assert _tick(mode, 2, _state(2)).payload["move_x"] == -100
    monkeypatch.setattr(mode._driver, "tick_recovery",
                        lambda *args, **kwargs: (None, "stuck_unrecoverable", False, False))
    _tick(mode, 3, _state(3))
    assert abs(mode._excluded_bearing) == pytest.approx(math.pi)
