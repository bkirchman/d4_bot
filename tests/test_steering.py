from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.contrib.ml import Detection
from framework.interfaces import StampedFrame

from d4_bot.recovery import RecoveryDirective, StuckMonitor
from d4_bot.state import GameState
from d4_bot.steering import PRE_EFFECT_SETTLING_TICKS, SteeringDriver, SteeringVector
from test_navigation_arrival import _make_config


def _driver(*, latency: int = 0, **overrides: object) -> tuple[SteeringDriver, StuckMonitor]:
    config = {
        **_make_config(),
        "stuck_window_ticks": 1,
        "stuck_event_budget": 8,
        "recovery_reverse_ticks": 4,
        "recovery_interact_press_count": 2,
        "recovery_interact_press_interval_ticks": 2,
        "recovery_reapproach_ticks": 3,
        **overrides,
    }
    commands = CommandRegistry()
    commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
    commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
    monitor = StuckMonitor(
        latency, config, recovery_reverse_ticks=config["recovery_reverse_ticks"],
        recovery_interact_press_count=config["recovery_interact_press_count"],
        recovery_interact_press_interval_ticks=config["recovery_interact_press_interval_ticks"],
    )
    return SteeringDriver(commands, latency, config, monitor), monitor


def _frame(frame_id: int) -> StampedFrame:
    return StampedFrame(frame_id, frame_id / 60, None)


@pytest.mark.parametrize(("offsets", "expected"), [
    ([60, -60, 120, -120], [60, -60, 120, -120, 60]),
    (None, [45, -45, 45, -45, 45]),
])
def test_reapproach_offsets_cycle(offsets, expected):
    kwargs = {} if offsets is None else {"recovery_reapproach_offsets_degrees": offsets}
    driver, _ = _driver(**kwargs)
    directive = RecoveryDirective(3, None, {})
    got = []
    for i in range(5):
        active = driver._build_recovery_execution(_frame(i), directive, lambda: SteeringVector(1, 0))
        vector = driver._recovery_movement_vector(active, driver._recovery_reverse_ticks)
        got.append(round(math.degrees(math.atan2(vector.y, vector.x))))
    assert got == expected


def _state(frame_id: int) -> GameState:
    return GameState(
        frame_id, frame_id / 60, False, frame_id,
        nav_arrows=[Detection("nav_arrow", 0.9, (0, 0, 10, 10), frame_id)],
        nav_arrows_frame_id=frame_id,
    )


def _emit(driver: SteeringDriver, frame_id: int, vector: SteeringVector | None, *, fps: float = 60,
          stale: bool = False, stale_ticks: int = 0, exhausted: bool = False):
    return driver.emit_on_cadence(
        _frame(frame_id), {"capture": SimpleNamespace(fps=fps)},
        lambda: (vector, stale, stale_ticks, exhausted),
    )


def test_cadence_uses_attempts_and_elapsed_time_at_capture_fps() -> None:
    driver, _ = _driver(emission_interval_ms=100)
    vector = SteeringVector(1, 0)
    assert _emit(driver, 0, vector) is not None
    for frame_id in range(1, 6):
        assert _emit(driver, frame_id, vector) is None
    assert _emit(driver, 6, None, exhausted=True, stale_ticks=7) is None
    assert driver.last_skip_emission_frame_id == 6
    assert driver.last_skip_emission_stale_ticks == 7
    assert _emit(driver, 7, vector) is None
    assert _emit(driver, 12, vector, stale=True) is not None
    assert driver.last_emission_stale_reuse
    assert driver.last_skip_emission_frame_id is None
    assert driver.last_skip_emission_stale_ticks is None


def test_cadence_uses_elapsed_timestamps_without_capture_service() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    for frame_id in range(6):
        action = driver.emit_on_cadence(StampedFrame(frame_id, frame_id / 24, None), {}, resolve)
        assert (action is not None) == (frame_id in (0, 5))
    assert driver.last_emission_attempt_frame_id == 5
    assert driver.last_emission_attempt_timestamp == 5 / 24


def test_cadence_60fps_timestamps_match_frame_pacing() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    for frame_id in range(25):
        action = driver.emit_on_cadence(_frame(frame_id), {}, resolve)
        assert (action is not None) == (frame_id in (0, 12, 24))


def test_cadence_100ms_at_60fps_emits_every_six_ticks() -> None:
    driver, _ = _driver(emission_interval_ms=100)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    emissions = [
        frame_id for frame_id in range(60)
        if driver.emit_on_cadence(_frame(frame_id), {}, resolve) is not None
    ]
    assert emissions == list(range(0, 60, 6))


def test_cadence_tolerance_boundary() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    assert driver.emit_on_cadence(StampedFrame(0, 0.0, None), {}, resolve) is not None
    assert driver.emit_on_cadence(StampedFrame(100, 0.199998, None), {}, resolve) is None
    assert driver.emit_on_cadence(StampedFrame(101, math.nextafter(0.2, -math.inf), None), {}, resolve) is not None


@pytest.mark.parametrize("timestamp", [-1.0, math.nan, math.inf, None])
def test_invalid_or_backward_timestamp_falls_back_to_frame_id(timestamp: float | None) -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    services = {"capture": SimpleNamespace(fps=60)}
    assert driver.emit_on_cadence(StampedFrame(0, 1.0, None), services, resolve) is not None
    assert driver.emit_on_cadence(StampedFrame(5, timestamp, None), services, resolve) is None
    assert driver.last_emission_attempt_frame_id == 0
    assert driver.emit_on_cadence(StampedFrame(12, timestamp, None), services, resolve) is not None
    assert driver.last_emission_attempt_frame_id == 12
    assert driver.last_emission_attempt_timestamp == timestamp or (
        isinstance(timestamp, float) and math.isnan(timestamp)
        and math.isnan(driver.last_emission_attempt_timestamp)
    )
    assert driver.emit_on_cadence(StampedFrame(24, 2.0, None), services, resolve) is not None
    assert driver.last_emission_attempt_timestamp == 2.0


def test_missing_direction_still_updates_timestamp_attempt() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    no_direction = lambda: (None, False, 0, False)
    direction = lambda: (SteeringVector(1, 0), False, 0, False)
    assert driver.emit_on_cadence(StampedFrame(0, 0.0, None), {}, no_direction) is None
    assert driver.last_emission_attempt_frame_id == 0
    assert driver.last_emission_attempt_timestamp == 0.0
    assert driver.emit_on_cadence(StampedFrame(100, 0.1, None), {}, direction) is None
    assert driver.emit_on_cadence(StampedFrame(101, 0.2, None), {}, direction) is not None


def test_non_numeric_timestamp_falls_back_and_next_call_recovers() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    services = {"capture": SimpleNamespace(fps=60)}
    assert driver.emit_on_cadence(StampedFrame(0, 1.0, None), services, resolve) is not None
    invalid = StampedFrame(12, "invalid", None)
    assert driver.emit_on_cadence(invalid, services, resolve) is not None
    assert driver.last_emission_attempt_timestamp is None
    assert driver.emit_on_cadence(StampedFrame(24, 2.0, None), services, resolve) is not None
    assert driver.last_emission_attempt_timestamp == 2.0


def test_fallback_requires_nominal_capture_fps() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    assert driver.emit_on_cadence(StampedFrame(0, 1.0, None), {}, resolve) is not None
    with pytest.raises(ValueError, match="capture.*fps"):
        driver.emit_on_cadence(StampedFrame(12, math.nan, None), {}, resolve)


def test_timestamp_regression_since_skipped_frame_uses_frame_id() -> None:
    driver, _ = _driver(emission_interval_ms=200)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    services = {"capture": SimpleNamespace(fps=60)}
    assert driver.emit_on_cadence(StampedFrame(0, 1.0, None), services, resolve) is not None
    assert driver.emit_on_cadence(StampedFrame(5, 1.15, None), services, resolve) is None
    assert driver.emit_on_cadence(StampedFrame(12, 1.1, None), services, resolve) is not None
    assert driver.last_emission_attempt_timestamp == 1.1


@pytest.mark.parametrize("fps", [24.0, 23.7])
def test_cadence_slow_capture_over_five_seconds_has_overlapping_bursts(fps: float) -> None:
    driver, _ = _driver(emission_interval_ms=200, burst_duration_ms=400)
    resolve = lambda: (SteeringVector(1, 0), False, 0, False)
    actions = [
        action for frame_id in range(math.ceil(5 * fps))
        if (action := driver.emit_on_cadence(StampedFrame(frame_id, frame_id / fps, None), {}, resolve)) is not None
    ]
    assert 23 <= len(actions) <= 26
    assert all(
        (current.timestamp - previous.timestamp) * 1000 <= previous.payload["move_duration"]
        for previous, current in zip(actions, actions[1:])
    )


def test_stick_scaling_rounding_and_clamping() -> None:
    driver, _ = _driver()
    action = _emit(driver, 0, SteeringVector(1.7, -0.555))
    assert action is not None
    assert action.payload == {"move_duration": 400, "move_x": 100, "move_y": -56}
    action = _emit(driver, 6, SteeringVector(-2.0, 1.1))
    assert action is not None
    assert action.payload == {"move_duration": 400, "move_x": -100, "move_y": 100}


def test_significant_change_and_pre_effect_window_boundaries() -> None:
    driver, _ = _driver(latency=3, emission_interval_ms=1)
    assert _emit(driver, 0, SteeringVector(1, 0)) is not None
    assert driver.last_emission_sig_change
    assert driver.direction_stale_after_frame_id() == 3
    assert all(driver.in_pre_effect_window(i) for i in range(3 + PRE_EFFECT_SETTLING_TICKS))
    assert not driver.in_pre_effect_window(3 + PRE_EFFECT_SETTLING_TICKS)
    small = math.radians(10)
    assert _emit(driver, 5, SteeringVector(math.cos(small), math.sin(small))) is not None
    assert not driver.last_emission_sig_change
    assert driver.last_significant_change_frame_id == 0
    assert not driver.in_pre_effect_window(5)
    large = math.radians(40)
    assert _emit(driver, 6, SteeringVector(math.cos(large), math.sin(large))) is not None
    assert driver.last_emission_sig_change
    assert driver.last_significant_change_frame_id == 6
    assert driver.direction_stale_after_frame_id() == 9
    assert all(driver.in_pre_effect_window(i) for i in range(6, 6 + 3 + PRE_EFFECT_SETTLING_TICKS))
    assert not driver.in_pre_effect_window(6 + 3 + PRE_EFFECT_SETTLING_TICKS)


def test_recovery_rungs_press_schedule_and_alternating_reapproach() -> None:
    driver, monitor = _driver()
    bearing = lambda: SteeringVector(1, 0)
    actions = {}
    starts = []
    for i in range(30):
        action, terminal, started, _ = driver.tick_recovery(_frame(i), _state(i), bearing)
        assert terminal is None
        if started:
            assert driver.active_recovery is not None
            starts.append((i, driver.active_recovery.directive.rung))
        if action is not None:
            actions[i] = action.payload
        if len(starts) >= 6 and i >= starts[-1][0] + 4:
            break
    assert [rung for _, rung in starts] == [1, 2, 3, 1, 2, 3]
    rung1, rung2, rung3, _, _, second_rung3 = [start for start, _ in starts]
    assert actions[rung1] == {"button_2": 1, "button_2_duration": 80}
    assert actions[rung2] == {"move_duration": 400, "move_x": -100, "move_y": 0, "button_2": 1, "button_2_duration": 80}
    assert actions[rung2 + 1] == {"move_duration": 400, "move_x": -100, "move_y": 0}
    assert actions[rung2 + 2] == actions[rung2]
    assert actions[rung3] == {"move_duration": 400, "move_x": -100, "move_y": 0}
    assert actions[rung3 + 4] == {"move_duration": 400, "move_x": 71, "move_y": 71}
    assert actions[second_rung3 + 4] == {"move_duration": 400, "move_x": 71, "move_y": -71}
    assert monitor.stuck_event_count == 6


def test_reset_transient_preserves_run_history_and_alternating_side() -> None:
    driver, monitor = _driver(emission_interval_ms=1)
    assert _emit(driver, 0, SteeringVector(1, 0)) is not None
    for i in range(2, 30):
        driver.tick_recovery(_frame(i), _state(i), lambda: SteeringVector(1, 0))
        if driver.active_recovery is not None and driver.active_recovery.directive.rung == 3:
            break
    assert driver.active_recovery is not None and driver.active_recovery.directive.rung == 3
    assert driver.reapproach_left_next is False
    count = monitor.stuck_event_count
    significant_frame = driver.last_significant_change_frame_id
    last_burst = driver.last_burst_frame_id
    driver.reset_transient()
    assert driver.active_recovery is None
    assert driver.previous_burst_direction is None
    assert driver.last_emission_attempt_frame_id is None
    assert driver.last_emission_attempt_timestamp is None
    assert driver._last_cadence_frame_timestamp is None
    assert driver.reapproach_left_next is False
    assert monitor.stuck_event_count == count
    assert driver.last_significant_change_frame_id == significant_frame
    assert driver.last_burst_frame_id == last_burst
    assert monitor._ladder.current_rung == 1
    assert not monitor._raw_motion_history


def test_recovery_without_bearing_and_terminal_budget() -> None:
    driver, monitor = _driver(stuck_event_budget=3)
    action, terminal, started, finished = driver.tick_recovery(_frame(0), _state(0), lambda: None)
    assert action is not None and terminal is None and started and not finished
    assert driver.tick_recovery(_frame(1), _state(1), lambda: None) == (None, None, False, True)
    assert driver.tick_recovery(_frame(2), _state(2), lambda: None) == (None, None, False, False)
    assert driver.active_recovery is None
    assert driver.tick_recovery(_frame(3), _state(3), lambda: None) == (None, "stuck_unrecoverable", False, False)
    assert monitor.stuck_event_count == 3
