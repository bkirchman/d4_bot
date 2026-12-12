from __future__ import annotations

from dataclasses import replace

import pytest

from d4_bot.detectors.reward_dialog import RewardDialogResult
from d4_bot.state import GameState
from d4_bot.turnin_reward import choose_row, next_reward_action, steps_to_row
from framework.interfaces import Action


@pytest.mark.parametrize(("rows", "expected"), [
    (("junk", "starred", "starred", "other"), 1),
    (("other", "junk", "starred", "junk"), 2),
    (("junk", "other", "other", "junk"), 1),
    (("junk", "junk", "junk", "junk"), 0),
    (("junk", "other", "starred"), 2),
    (("junk", "other", "junk"), 1),
    (("junk", "junk", "junk"), 0),
])
def test_choose_row(rows: tuple, expected: int) -> None:
    assert choose_row(rows) == expected


@pytest.mark.parametrize(("start", "target", "expected"), [
    (0, 3, 3), (3, 0, -3), (1, 1, 0), (2, 1, -1), (2, 3, 1),
])
def test_steps_to_row(start: int, target: int, expected: int) -> None:
    assert steps_to_row(start, target) == expected


@pytest.mark.parametrize("rows", [(), ("junk",), ("junk", "junk", "junk", "invalid")])
def test_invalid_rows_rejected(rows: tuple) -> None:
    with pytest.raises(ValueError, match="rows"):
        choose_row(rows)


@pytest.mark.parametrize(("start", "target"), [(-1, 0), (0, 4), (True, 0), (0, 1.0)])
def test_invalid_indices_rejected(start: int, target: int) -> None:
    with pytest.raises(ValueError, match="indices"):
        steps_to_row(start, target)


def test_three_row_bounds() -> None:
    assert steps_to_row(0, 2, 3) == 2
    with pytest.raises(ValueError, match="indices"):
        steps_to_row(0, 3, 3)
    with pytest.raises(ValueError, match="row_count"):
        steps_to_row(0, 0, 5)


def test_three_row_navigation_obeys_freshness() -> None:
    def row_state(frame: int, selected: int) -> GameState:
        result = RewardDialogResult(True, ("junk", "junk", "starred"), selected, frame)
        return GameState(frame, 0, False, frame, reward_dialog=result, reward_dialog_frame_id=frame)
    first = next_reward_action(row_state(10, 0), 3, None)
    assert isinstance(first, Action) and first.payload["hat_y"] == -1
    assert next_reward_action(row_state(12, 1), 3, 10) is None
    second = next_reward_action(row_state(13, 1), 3, 10)
    assert isinstance(second, Action) and second.payload["hat_y"] == -1
    accept = next_reward_action(row_state(16, 2), 3, 13)
    assert isinstance(accept, Action) and accept.payload["button_1"] == 1


def state(read: int, highlight: int | None, present: bool = True, frame: int | None = None) -> GameState:
    result = RewardDialogResult(present, ("junk", "junk", "starred", "junk") if present else (), highlight, read)
    return GameState(read if frame is None else frame, 123.5, False, read, reward_dialog=result, reward_dialog_frame_id=read)


def test_closed_loop_waits_moves_accepts_and_finishes() -> None:
    first = next_reward_action(state(10, 0), 3, None)
    assert isinstance(first, Action) and first.payload == {"hat_x": 0, "hat_y": -1, "hat_duration": 80}
    assert next_reward_action(state(12, 1), 3, 10) is None
    second = next_reward_action(state(13, 1), 3, 10)
    assert isinstance(second, Action) and second.payload == first.payload
    assert next_reward_action(state(15, 2), 3, 13) is None
    accept = next_reward_action(state(16, 2), 3, 13)
    assert isinstance(accept, Action) and accept.payload == {"button_1": 1, "button_1_duration": 80}
    assert (accept.frame_id, accept.timestamp) == (16, 123.5)
    assert next_reward_action(state(18, None, False), 3, 16) is None
    assert next_reward_action(state(19, None, False), 3, 16) == "done"


def test_moves_up_without_wrapping() -> None:
    action = next_reward_action(state(7, 3), 2, None)
    assert isinstance(action, Action) and action.payload == {"hat_x": 0, "hat_y": 1, "hat_duration": 80}


def test_unknown_or_absent_and_cached_reads_do_not_press() -> None:
    assert next_reward_action(GameState(0, 0, False, 0), 2, None) is None
    assert next_reward_action(state(3, None, False), 2, None) is None
    assert next_reward_action(state(3, None), 2, None) is None
    assert next_reward_action(state(3, 0, frame=4), 2, None) is None
    assert next_reward_action(state(3, 0, frame=5), 2, 4) is None
    assert next_reward_action(replace(state(3, 0), reward_dialog_frame_id=2), 2, None) is None
    assert next_reward_action(state(3, 0, frame=2), 2, None) is None


def test_zero_latency_still_requires_a_new_read() -> None:
    assert next_reward_action(state(3, 2), 0, 3) is None
    assert isinstance(next_reward_action(state(4, 2), 0, 3), Action)


@pytest.mark.parametrize("timestamp", [0.0, 0.001, 12345.0])
def test_latency_uses_frame_ids_not_fps_or_elapsed_seconds(timestamp: float) -> None:
    waiting = replace(state(12, 1), timestamp=timestamp)
    ready = replace(state(13, 1), timestamp=timestamp)
    assert next_reward_action(waiting, 3, 10) is None
    assert isinstance(next_reward_action(ready, 3, 10), Action)


@pytest.mark.parametrize("latency", [-1, True, 1.5])
def test_invalid_latency_rejected(latency: int) -> None:
    with pytest.raises(ValueError, match="latency_frames"):
        next_reward_action(state(0, 0), latency, None)


@pytest.mark.parametrize("last_press", [-1, True, 1.5])
def test_invalid_last_press_rejected(last_press: int) -> None:
    with pytest.raises(ValueError, match="last_press_frame_id"):
        next_reward_action(state(0, 0), 1, last_press)
