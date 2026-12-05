from __future__ import annotations

from dataclasses import replace

import pytest

from d4_bot.processors.navigation import NavigationState
from d4_bot.state import GameState, StateDiff, diff
from test_navigation_arrival import (
    _FakeCapture,
    _frame,
    _make_config,
    _make_processor,
    _state,
    _state_with_raw,
)
from test_processor_step import (
    NavigationScriptedUpdater,
    _navigation_processor,
    _navigation_states,
)
from test_recovery import WINDOW_TICKS, _feed_motion, _last_directive, _make_monitor


SERVICES = {"capture": _FakeCapture(fps=60.0)}
SUSPENDED_ERROR = (
    "NavigationProcessor.step() called while suspended; call resume() first"
)


def test_reset_window_clears_full_history_and_resets_ladder_without_refunding_budget() -> None:
    monitor = _make_monitor()
    assert _last_directive(_feed_motion(monitor, [False] * WINDOW_TICKS)).rung == 1
    assert monitor._ladder.current_rung == 2
    _feed_motion(monitor, [False] * WINDOW_TICKS, pre_effect_elapsed=False)
    assert len(monitor._raw_motion_history) == WINDOW_TICKS

    monitor.reset_window()

    assert monitor.stuck_event_count == 1
    assert monitor._ladder.current_rung == 1
    assert not monitor._raw_motion_history
    outputs = _feed_motion(monitor, [False] * WINDOW_TICKS)
    assert all(output is None for output in outputs[:-1])
    assert _last_directive(outputs).rung == 1
    assert monitor.stuck_event_count == 2


def test_reset_window_preserves_terminal_directive_after_budget_spent() -> None:
    monitor = _make_monitor(budget=1)
    terminal = _last_directive(_feed_motion(monitor, [False] * WINDOW_TICKS))
    assert terminal.terminal_status == "stuck_unrecoverable"

    monitor.reset_window()

    assert monitor.stuck_event_count == 1
    assert monitor._ladder.current_rung == 1
    assert _feed_motion(monitor, [True], nav=False, pre_effect_elapsed=False) == [terminal]


@pytest.mark.parametrize("entrypoint", ["step", "process"])
def test_suspended_processor_rejects_execution(entrypoint: str) -> None:
    state = _state(frame_id=0, nav=True, pin_visible=True)
    processor = _make_processor([state])
    assert processor.is_suspended is False
    processor.suspend()

    with pytest.raises(RuntimeError) as error:
        if entrypoint == "step":
            processor.step(_frame(0), state, SERVICES)
        else:
            processor.process(_frame(0), SERVICES)

    assert str(error.value) == SUSPENDED_ERROR
    assert processor.latest_state is None


def test_suspend_only_sets_flag_and_is_idempotent() -> None:
    state = _state(frame_id=0, nav=True, pin_visible=True)
    processor = _make_processor([state])
    processor.step(_frame(0), state, SERVICES)
    before = vars(processor).copy()

    processor.suspend()
    processor.suspend()

    assert vars(processor) == {**before, "_suspended": True}


def test_is_suspended_is_read_only() -> None:
    processor = _make_processor([])
    with pytest.raises(AttributeError):
        setattr(processor, "is_suspended", True)
    assert processor.is_suspended is False


@pytest.mark.parametrize("rung", [1, 2, 3])
def test_resume_cancels_active_recovery_without_stale_payload(rung: int) -> None:
    config = _make_config()
    config["stuck_window_ticks"] = 4
    processor = _make_processor([], config)
    initial = _state_with_raw(frame_id=0, nav=True, pin_visible=True, raw_moving=False)
    for frame_id in range(200):
        state = replace(
            _state_with_raw(frame_id=frame_id, nav=True, pin_visible=True, raw_moving=False),
            nav_arrows=initial.nav_arrows,
            nav_arrows_frame_id=initial.nav_arrows_frame_id,
        )
        processor.step(_frame(frame_id), state, SERVICES)
        if processor.active_recovery_rung == rung:
            break
    else:
        pytest.fail(f"recovery rung {rung} did not start")
    assert processor.nav_state is NavigationState.STUCK_RECOVERY
    event_count = processor.stuck_event_count
    next_reapproach_left = processor._reapproach_left_next

    processor.suspend()
    assert processor.active_recovery_rung == rung
    processor.resume()

    assert processor.is_suspended is False
    assert processor.active_recovery_rung is None
    assert processor.nav_state is NavigationState.STEERING
    assert processor.stuck_event_count == event_count
    assert processor._reapproach_left_next == next_reapproach_left
    assert processor._stuck_monitor._ladder.current_rung == 1
    next_id = frame_id + 1
    action = processor.step(_frame(next_id), replace(state, frame_id=next_id), SERVICES)
    assert action is None
    assert processor.nav_state is NavigationState.STEERING
    assert processor.active_recovery_rung is None


def test_first_same_direction_burst_after_resume_is_significant_and_opens_pre_effect() -> None:
    processor = _make_processor([])
    before = _state(frame_id=0, nav=True, pin_visible=True)
    first_action = processor.step(_frame(0), before, SERVICES)
    assert first_action is not None
    assert processor.last_significant_change_frame_id == 0

    processor.suspend()
    processor.resume()

    assert processor.last_significant_change_frame_id == 0
    after = _state(frame_id=1, nav=True, pin_visible=True)
    action = processor.step(_frame(1), after, SERVICES)
    assert action is not None
    assert action.payload == first_action.payload
    assert processor.last_emission_sig_change is True
    assert processor.last_significant_change_frame_id == 1
    assert processor.nav_state is NavigationState.PRE_EFFECT


def test_resume_requires_full_new_quiet_window_before_stuck_verdict() -> None:
    config = _make_config()
    config["stuck_window_ticks"] = 8
    processor = _make_processor([], config)
    for frame_id in range(config["stuck_window_ticks"] - 1):
        state = _state_with_raw(frame_id=frame_id, nav=True, pin_visible=True, raw_moving=False)
        processor.step(_frame(frame_id), state, SERVICES)
    assert processor.stuck_event_count == 0
    assert len(processor._stuck_monitor._raw_motion_history) == config["stuck_window_ticks"] - 1

    processor.suspend()
    processor.resume()

    for offset in range(config["stuck_window_ticks"]):
        frame_id = 100 + offset
        state = _state_with_raw(frame_id=frame_id, nav=True, pin_visible=True, raw_moving=False)
        action = processor.step(_frame(frame_id), state, SERVICES)
        if offset < config["stuck_window_ticks"] - 1:
            assert processor.stuck_event_count == 0
            assert processor.active_recovery_rung is None
            assert action is None or "button_2" not in action.payload
        else:
            assert processor.stuck_event_count == 1
            assert processor.active_recovery_rung == 1
            assert action is not None
            assert action.payload["button_2"] == 1


@pytest.mark.parametrize("pin_visible", [False, True], ids=["compound", "backstop"])
def test_arrival_after_resume_requires_fresh_confirmation_ticks(pin_visible: bool) -> None:
    config = _make_config()
    threshold = (
        config["nav_arrow_only_arrival_backstop_ticks"]
        if pin_visible else config["arrival_confirm_ticks"]
    )
    processor = _make_processor([], config)
    initial = _state(frame_id=0, nav=True, pin_visible=True)
    processor.step(_frame(0), initial, SERVICES)
    for frame_id in range(1, threshold):
        state = _state(frame_id=frame_id, nav=False, pin_visible=pin_visible)
        processor.step(_frame(frame_id), state, SERVICES)
    assert processor.nav_arrow_lost_ticks == threshold - 1
    assert processor.both_lost_ticks == (0 if pin_visible else threshold - 1)

    processor.suspend()
    processor.resume()

    assert processor.target_acquired is True
    assert processor.both_lost_ticks == processor.nav_arrow_lost_ticks == 0
    for offset in range(threshold):
        frame_id = 100 + offset
        state = _state(frame_id=frame_id, nav=False, pin_visible=pin_visible)
        processor.step(_frame(frame_id), state, SERVICES)
        if offset < threshold - 1:
            assert processor.terminal_status is None
        else:
            assert processor.terminal_status == ("pin_not_reached" if pin_visible else "arrived")
            assert processor.nav_state is (NavigationState.SEARCHING if pin_visible else NavigationState.ARRIVED)
            assert processor.arrival_via_backstop is False


def test_resume_resets_exact_transient_state() -> None:
    processor = _make_processor([])
    processor.step(_frame(0), _state(frame_id=0, nav=True, pin_visible=True), SERVICES)
    for frame_id in range(1, 4):
        processor.step(_frame(frame_id), _state(frame_id=frame_id), SERVICES)
    assert processor.nav_state is NavigationState.SEARCHING
    assert processor.stale_ticks_since_non_stale_detection > 0
    processor.suspend()
    before = vars(processor).copy()
    driver = processor._steering_driver
    driver_before = vars(driver).copy()

    processor.resume()

    expected = {
        **before,
        "_suspended": False,
        "_state": NavigationState.STEERING,
        "_last_known_good_direction": None,
        "_last_known_good_direction_frame_id": None,
        "_search_started_frame_id": None,
        "_nav_lost_started_frame_id": None,
        "_both_lost_ticks": 0,
        "_nav_arrow_lost_ticks": 0,
        "_prev_state": None,
        "_last_non_stale_detection_observed_frame_id": None,
        "_stale_ticks_since_non_stale_detection": 0,
    }
    assert vars(processor) == expected
    assert vars(driver) == {
        **driver_before,
        "active_recovery": None,
        "previous_burst_direction": None,
        "last_emission_attempt_frame_id": None,
        "last_emission_attempt_timestamp": None,
        "_last_cadence_frame_timestamp": None,
    }


def test_resume_diffs_from_no_previous_state() -> None:
    processor = _make_processor([])
    previous_states: list[GameState | None] = []

    def recording_diff(previous: GameState | None, current: GameState) -> StateDiff:
        previous_states.append(previous)
        return diff(previous, current)

    processor._state_differ = recording_diff
    processor.step(_frame(0), _state(frame_id=0, nav=True), SERVICES)
    processor.step(_frame(1), _state(frame_id=1, nav=True), SERVICES)
    assert previous_states[-1] is not None

    processor.suspend()
    processor.resume()
    processor.step(_frame(100), _state(frame_id=100, nav=True), SERVICES)

    assert previous_states[-1] is None


def test_never_suspended_preserves_existing_step_process_parity_sequence() -> None:
    states = _navigation_states()
    process_processor = _navigation_processor(NavigationScriptedUpdater(states))
    step_processor = _navigation_processor(None)
    emitted = False

    for state in states:
        frame = _frame(state.frame_id)
        process_action = process_processor.process(frame, SERVICES)
        step_action = step_processor.step(frame, state, SERVICES)
        emitted |= process_action is not None
        assert (process_action.payload if process_action is not None else None) == (
            step_action.payload if step_action is not None else None
        )
        assert process_processor.nav_state == step_processor.nav_state
        assert process_processor.terminal_status == step_processor.terminal_status
        assert not process_processor.is_suspended
        assert not step_processor.is_suspended

    assert emitted
    assert process_processor.last_significant_change_frame_id == 1
    assert step_processor.last_significant_change_frame_id == 1
    assert process_processor.terminal_status == "arrived"
    assert process_processor.nav_state is NavigationState.ARRIVED


def test_resume_when_not_suspended_is_noop() -> None:
    processor = _make_processor([])
    processor.step(_frame(0), _state(frame_id=0, nav=True, pin_visible=True), SERVICES)
    before = vars(processor).copy()
    history = list(processor._stuck_monitor._raw_motion_history)

    processor.resume()

    assert vars(processor) == before
    assert list(processor._stuck_monitor._raw_motion_history) == history


@pytest.mark.parametrize("pin_visible", [False, True], ids=["compound", "backstop"])
def test_suspend_when_terminal_is_noop(pin_visible: bool) -> None:
    config = _make_config()
    processor = _make_processor([], config)
    processor.step(_frame(0), _state(frame_id=0, nav=True, pin_visible=True), SERVICES)
    for frame_id in range(1, config["nav_arrow_only_arrival_backstop_ticks"] + 1):
        processor.step(
            _frame(frame_id),
            _state(frame_id=frame_id, nav=False, pin_visible=pin_visible),
            SERVICES,
        )
    assert processor.is_terminal
    assert processor.terminal_status == ("pin_not_reached" if pin_visible else "arrived")
    assert processor.arrival_via_backstop is False
    before = vars(processor).copy()

    processor.suspend()
    processor.resume()

    assert vars(processor) == before
    assert processor.is_suspended is False


def test_resume_preserves_terminal_state_if_terminal_while_suspended() -> None:
    processor = _make_processor([])
    processor.suspend()
    processor._terminal_status = "arrived"
    processor._state = NavigationState.ARRIVED
    processor._arrival_via_backstop = True

    processor.resume()

    assert processor.is_suspended is False
    assert processor.terminal_status == "arrived"
    assert processor.nav_state is NavigationState.ARRIVED
    assert processor.arrival_via_backstop is True
