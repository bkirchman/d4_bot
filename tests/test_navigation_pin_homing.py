from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.contrib.ml import Detection
from framework.interfaces import StampedFrame
from d4_bot.navigation_config import validate_pin_homing_config
from d4_bot.processors.navigation import NavigationProcessor, NavigationState
from d4_bot.recovery import RecoveryDirective
from d4_bot.state import GameState, diff
from d4_bot.steering import PRE_EFFECT_SETTLING_TICKS
from test_navigation_arrival import _FakeCapture, _make_config


IMAGE = np.zeros((1080, 1920, 3), dtype=np.uint8)
SERVICES = {"capture": _FakeCapture(60.0)}
CENTER = (1750, 155)


def processor(*, latency: int = 3, **overrides: object) -> NavigationProcessor:
    config = {
        **_make_config(), "pin_homing_enabled": True, "nav_arrow_only_arrival_backstop_ticks": 1000,
        **overrides,
    }
    commands = CommandRegistry()
    commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
    commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
    return NavigationProcessor(None, diff, commands, latency_frames=latency, config=config)


def state(frame_id: int, pin: tuple[int, int] | None = (1850, 155), *, arrow: bool = False) -> GameState:
    arrows = [Detection("nav_arrow", 0.9, (1295, 445, 10, 10), frame_id)] if arrow else []
    return GameState(
        frame_id=frame_id, timestamp=frame_id / 60, character_moving=True,
        character_moving_frame_id=frame_id, character_moving_raw=True,
        nav_arrows=arrows, nav_arrows_frame_id=frame_id if arrow else None,
        pin_visible=pin is not None, pin_position=pin,
    )


def step(nav: NavigationProcessor, game_state: GameState):
    frame = StampedFrame(game_state.frame_id, game_state.timestamp, IMAGE)
    return nav.step(frame, game_state, SERVICES)


@pytest.mark.parametrize("offset", [(80, 60), (-80, 60), (-80, -60), (80, -60)])
def test_homing_continues_on_cadence_in_each_quadrant(offset: tuple[int, int]) -> None:
    nav = processor()
    pin = (CENTER[0] + offset[0], CENTER[1] + offset[1])
    actions = [step(nav, state(i, pin, arrow=i == 0)) for i in range(25)]
    emitted = [action for action in actions if action is not None]
    assert [action.frame_id for action in emitted] == [0, 6, 12, 18, 24]
    for action in emitted[1:]:
        assert action.payload["move_x"] == offset[0]
        assert action.payload["move_y"] == offset[1]
    assert nav.terminal_status is None
    assert nav.nav_state in {NavigationState.STEERING, NavigationState.PRE_EFFECT}


def test_pin_disappearing_confirms_primary_arrival() -> None:
    nav = processor()
    for i in range(15):
        step(nav, state(i, arrow=i == 0))
    for i in range(15, 19):
        step(nav, state(i, None))
    assert nav.terminal_status == "arrived"
    assert nav.arrival_reason == "pin_gone"
    assert not nav.arrival_via_backstop


def test_pin_near_confirmation_and_no_emission() -> None:
    nav = processor()
    for i in range(11):
        assert step(nav, state(i, (1762, 155), arrow=True)) is None
    assert nav.terminal_status is None
    assert step(nav, state(11, (1762, 155), arrow=True)) is None
    assert nav.terminal_status == "arrived"
    assert nav.arrival_reason == "pin_near"
    assert not nav.arrival_via_backstop


def test_near_streak_resets_and_backstop_at_radius_arrives() -> None:
    nav = processor(pin_arrival_confirm_ticks=50, nav_arrow_only_arrival_backstop_ticks=8)
    for i in range(8):
        step(nav, state(i, (1762, 155) if i else (1800, 155)))
    assert nav.terminal_status == "arrived"
    assert nav.arrival_reason == "pin_near"
    assert not nav.arrival_via_backstop


def test_pin_near_confirmation_requires_consecutive_ticks() -> None:
    nav = processor(latency=0, pin_arrival_confirm_ticks=3)
    step(nav, state(0, CENTER))
    step(nav, state(1, CENTER))
    step(nav, state(2, (1800, 155)))
    step(nav, state(3, CENTER))
    step(nav, state(4, CENTER))
    assert nav.terminal_status is None
    step(nav, state(5, CENTER))
    assert nav.terminal_status == "arrived"
    assert nav.arrival_reason == "pin_near"


def test_far_pin_backstop_is_failure() -> None:
    nav = processor(nav_arrow_only_arrival_backstop_ticks=12)
    for i in range(20):
        step(nav, state(i))
    assert nav.terminal_status == "pin_not_reached"
    assert nav.arrival_reason is None
    assert not nav.arrival_via_backstop


def test_fresh_arrow_takes_over_at_next_cadence() -> None:
    nav = processor()
    for i in range(18):
        step(nav, state(i, (1750, 55)))
    action = step(nav, state(18, (1750, 55), arrow=True))
    assert action is not None
    assert action.payload["move_x"] == 100
    assert action.payload["move_y"] == 0
    assert not nav.last_emission_stale_reuse


def test_pin_becoming_visible_leaves_searching_and_emits() -> None:
    nav = processor()
    step(nav, state(0, None))
    assert nav.nav_state is NavigationState.SEARCHING
    action = step(nav, state(6))
    assert action is not None and action.payload["move_x"] == 100
    assert nav.nav_state is not NavigationState.SEARCHING


@pytest.mark.parametrize("kind", ["wrong_class", "zero_vector"])
def test_unusable_arrow_falls_back_to_pin(kind: str) -> None:
    nav = processor()
    arrow = (Detection("other", 0.9, (1295, 445, 10, 10), 0) if kind == "wrong_class"
             else Detection("nav_arrow", 0.9, (955, 445, 10, 10), 0))
    action = step(nav, replace(state(0, (1750, 55)), nav_arrows=[arrow], nav_arrows_frame_id=0))
    assert action is not None
    assert action.payload["move_x"] == 0 and action.payload["move_y"] == -100


def test_progress_guard_waits_for_latency_and_window() -> None:
    latency = 3
    window = 9
    nav = processor(latency=latency, pin_progress_window_ticks=window)
    end = latency + PRE_EFFECT_SETTLING_TICKS + window
    for i in range(end):
        step(nav, state(i))
        assert nav.terminal_status is None
    step(nav, state(end))
    assert nav.terminal_status == "pin_not_reached"


def test_progress_at_threshold_survives_multiple_windows() -> None:
    nav = processor(pin_progress_window_ticks=10)
    for i in range(45):
        distance = 100 - 8 * max(0, (i - 5) // 10)
        step(nav, state(i, (CENTER[0] + distance, CENTER[1])))
        assert nav.terminal_status is None


def test_progress_baseline_is_sampled_after_pre_effect() -> None:
    nav = processor(pin_progress_window_ticks=10)
    for i in range(15):
        distance = 100 if i == 0 else 90
        step(nav, state(i, (CENTER[0] + distance, CENTER[1])))
        assert nav.terminal_status is None
    step(nav, state(15, (CENTER[0] + 90, CENTER[1])))
    assert nav.terminal_status == "pin_not_reached"


def test_progress_window_restarts_after_pin_disappears() -> None:
    nav = processor(pin_progress_window_ticks=10, arrival_confirm_ticks=20)
    for i in range(10):
        step(nav, state(i))
    step(nav, state(10, None))
    for i in range(11, 24):
        step(nav, state(i))
        assert nav.terminal_status is None
    for i in range(24, 40):
        step(nav, state(i))
        if nav.is_terminal:
            break
    assert nav.terminal_status == "pin_not_reached"


def test_disabled_homing_preserves_search_but_backstop_fails() -> None:
    nav = processor(pin_homing_enabled=False, nav_arrow_only_arrival_backstop_ticks=12)
    actions = [step(nav, state(i, arrow=i == 0)) for i in range(13)]
    assert [action.frame_id for action in actions if action is not None] == [0]
    assert nav.nav_state is NavigationState.SEARCHING
    assert nav.terminal_status == "pin_not_reached"


def test_missing_position_is_not_usable_homing_or_arrival() -> None:
    nav = processor(nav_arrow_only_arrival_backstop_ticks=12)
    for i in range(12):
        step(nav, replace(state(i, None), pin_visible=True))
    assert nav.terminal_status == "pin_not_reached"
    assert nav.arrival_reason is None


def test_recovery_has_priority_during_pin_homing() -> None:
    nav = processor()
    directives = iter([None, RecoveryDirective(rung=1, command_name="press_b", parameters={"press_schedule_ticks": (0,)})])

    def update(_state: GameState, *, pre_effect_elapsed: bool = True, guide_visible: bool | None = None):
        assert guide_visible is True
        return next(directives, None)

    nav._stuck_monitor.update = update
    assert step(nav, state(0)) is not None
    action = step(nav, state(1))
    assert action is not None and action.payload["button_2"] == 1
    assert nav.active_recovery_rung == 1


def test_real_stuck_monitor_triggers_with_only_pin_visible() -> None:
    nav = processor(stuck_window_ticks=3)
    actions = []
    for i in range(10):
        actions.append(step(nav, replace(state(i), character_moving=False, character_moving_raw=False)))
        if nav.stuck_event_count:
            break
    assert nav.stuck_event_count == 1
    assert actions[-1] is not None and actions[-1].payload["button_2"] == 1


def test_travel_exit_code_for_pin_not_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_run_travel import _run_with_status

    code, output = _run_with_status(monkeypatch, "pin_not_reached")
    assert code == 2
    assert "TERMINAL status=pin_not_reached" in output


def test_travel_and_clear_propagate_pin_failure() -> None:
    from test_clear import _rig, _state, _tick

    clear, rig = _rig()
    _tick(clear, _state(0, 0))
    rig.non_fight.is_terminal = True
    rig.non_fight.terminal_status = "pin_not_reached"
    _tick(clear, _state(1, 1))
    assert rig.travel.terminal_status == "pin_not_reached"
    assert clear.terminal_status == "pin_not_reached"


@pytest.mark.parametrize(("key", "value"), [
    ("minimap_center_x", 0), ("minimap_center_y", 1.5), ("pin_homing_enabled", "false"),
    ("pin_arrival_radius_px", math.inf), ("pin_arrival_confirm_ticks", 0),
    ("pin_progress_min_px", -1), ("pin_progress_window_ticks", True),
])
def test_invalid_homing_config_is_rejected(key: str, value: object) -> None:
    config = _make_config()
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate_pin_homing_config(config)
