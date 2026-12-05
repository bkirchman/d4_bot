from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.contrib.ml import Detection
from framework.interfaces import StampedFrame

from d4_bot.processors.navigation import NavigationProcessor
from d4_bot.state import GameState, diff
from test_navigation_arrival import _FakeCapture, _make_config


GOLDEN = Path(__file__).parent / "fixtures" / "steering_parity_golden.json"
IMAGE = np.zeros((1080, 1920, 3), dtype=np.uint8)
SERVICES = {"capture": _FakeCapture(60.0)}


def _processor(**overrides: object) -> NavigationProcessor:
    config = {**_make_config(), "emission_interval_ms": 1, **overrides}
    commands = CommandRegistry()
    commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
    commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
    return NavigationProcessor(None, diff, commands, latency_frames=0, config=config)


def _state(frame_id: int, *, arrow: tuple[int, int] | None = (1300, 450),
           pin: bool = True, moving: bool = True) -> GameState:
    arrows = [] if arrow is None else [Detection("nav_arrow", 0.9, (*arrow, 10, 10), frame_id)]
    return GameState(
        frame_id=frame_id, timestamp=frame_id / 60, character_moving=moving,
        character_moving_frame_id=frame_id, character_moving_raw=moving,
        nav_arrows=arrows, nav_arrows_frame_id=frame_id if arrows else None, pin_visible=pin,
        pin_position=(1700, 100) if pin else None,
    )


def _drive(processor: NavigationProcessor, states: list[GameState], *, resume_at: int | None = None) -> list:
    records = []
    for state in states:
        if state.frame_id == resume_at:
            assert processor.active_recovery_rung is not None
            processor.suspend()
            processor.resume()
        frame = StampedFrame(state.frame_id, state.timestamp, IMAGE)
        action = processor.step(frame, state, SERVICES)
        records.append([
            processor.nav_state.value, action.payload if action is not None else None,
            processor.active_recovery_rung, processor.stuck_event_count, processor.terminal_status,
        ])
    return records


def _sequences() -> dict[str, list]:
    steering = [(1300, 450), (1300, 470), (1300, 480), (960, 800), (960, 810), (1300, 450)]
    return {
        "steering_changes": _drive(_processor(), [_state(i, arrow=point) for i, point in enumerate(steering)]),
        "stale_search_backstop": _drive(
            _processor(stale_direction_tolerance_ticks=2),
            [_state(0)] + [_state(i, arrow=None) for i in range(1, 15)],
        ),
        "search_guide_lost": _drive(_processor(), [_state(i, arrow=None, pin=False) for i in range(8)]),
        "arrival_both_lost": _drive(
            _processor(), [_state(0)] + [_state(i, arrow=None, pin=False) for i in range(1, 8)],
        ),
        "arrival_backstop": _drive(
            _processor(), [_state(0)] + [_state(i, arrow=None) for i in range(1, 15)],
        ),
        "recovery_budget": _drive(
            _processor(stuck_window_ticks=2, stuck_event_budget=7, recovery_reverse_ticks=4,
                       recovery_interact_press_count=3, recovery_interact_press_interval_ticks=2,
                       recovery_reapproach_ticks=3),
            [_state(i, moving=False) for i in range(60)],
        ),
        "suspend_recovery": _drive(
            _processor(stuck_window_ticks=2, stuck_event_budget=7, recovery_reverse_ticks=4,
                       recovery_interact_press_count=3, recovery_interact_press_interval_ticks=2,
                       recovery_reapproach_ticks=3),
            [_state(i, moving=False) for i in range(30)], resume_at=7,
        ),
    }


@pytest.mark.parametrize("scenario", [
    "steering_changes", "stale_search_backstop", "search_guide_lost", "arrival_both_lost",
    "arrival_backstop", "recovery_budget", "suspend_recovery",
])
def test_navigation_steering_parity(scenario: str) -> None:
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _sequences()[scenario] == expected[scenario]


def test_golden_scenarios_cover_recovery_and_terminal_paths() -> None:
    sequences = _sequences()
    assert sequences["steering_changes"][2][0] == "steering"
    assert sequences["steering_changes"][3][0] == "pre_effect"
    assert sequences["stale_search_backstop"][1][1] == sequences["stale_search_backstop"][0][1]
    assert sequences["stale_search_backstop"][3][:2] == ["searching", None]
    assert sequences["search_guide_lost"][3][4] == "guide_lost"
    assert sequences["arrival_both_lost"][4][4] == "arrived"
    assert sequences["arrival_backstop"][12][4] == "pin_not_reached"
    recovery = sequences["recovery_budget"]
    assert [recovery[i][2] for i in (2, 5, 11, 20, 23, 29)] == [1, 2, 3, 1, 2, 3]
    assert ["button_2" in recovery[i][1] for i in (5, 6, 7, 8)] == [True, False, True, False]
    assert recovery[15][1]["move_y"] > 0 and recovery[33][1]["move_y"] < 0
    assert recovery[38][4] == "stuck_unrecoverable"
    assert sequences["suspend_recovery"][6][2] == 2
    assert sequences["suspend_recovery"][7][2] is None
