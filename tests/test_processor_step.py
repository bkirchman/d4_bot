from __future__ import annotations

from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.contrib.ml import Detection
from framework.interfaces import StampedFrame

from d4_bot.combat.config import CombatConfig
from d4_bot.combat.loadout import CombatLoadout, SustainSpec
from d4_bot.processors.combat import CombatProcessor
from d4_bot.processors.navigation import NavigationProcessor
from d4_bot.state import GameState, GameStateUpdater, diff
from test_combat_processor import (
    BUTTONS,
    CONFIG as COMBAT_CONFIG,
    COOLDOWN,
    LOADOUT,
    _rig as combat_rig,
)
from test_navigation_arrival import (
    _FakeCapture,
    _frame,
    _make_config as navigation_config,
    _state as navigation_state,
)


class NavigationScriptedUpdater(GameStateUpdater):
    def __init__(self, states: list[GameState]) -> None:
        self.states = deque(states)

    def update(self, frame: StampedFrame) -> GameState:
        state = self.states.popleft()
        assert state.frame_id == frame.frame_id
        return state


def _navigation_processor(updater: GameStateUpdater | None) -> NavigationProcessor:
    config = navigation_config()
    config["emission_interval_ms"] = 1
    commands = CommandRegistry()
    commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
    commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
    return NavigationProcessor(updater, diff, commands, latency_frames=0, config=config)


def _navigation_states() -> list[GameState]:
    states = []
    for frame_id, bbox in (
        (0, (1400, 300, 10, 10)),
        (1, (450, 750, 10, 10)),
        (2, (450, 750, 10, 10)),
    ):
        state = navigation_state(frame_id=frame_id, nav=True, pin_visible=True)
        states.append(replace(
            state,
            nav_arrows=[Detection("nav_arrow", 0.9, bbox, frame_id)],
        ))
    states.extend(
        navigation_state(frame_id=frame_id, nav=False, pin_visible=False)
        for frame_id in range(3, 10)
    )
    return states


def test_navigation_step_process_parity_across_steering_loss_and_arrival() -> None:
    states = _navigation_states()
    process_processor = _navigation_processor(NavigationScriptedUpdater(states))
    step_processor = _navigation_processor(None)
    services = {"capture": _FakeCapture(fps=60.0)}
    actions = []

    for state in states:
        frame = _frame(state.frame_id)
        process_action = process_processor.process(frame, services)
        step_action = step_processor.step(frame, state, services)
        actions.append(process_action)
        assert (
            process_action.payload if process_action is not None else None
        ) == (
            step_action.payload if step_action is not None else None
        )
        assert process_processor.nav_state == step_processor.nav_state
        assert process_processor.terminal_status == step_processor.terminal_status

    assert any(action is not None for action in actions)
    assert process_processor.last_significant_change_frame_id == 1
    assert step_processor.last_significant_change_frame_id == 1
    assert process_processor.terminal_status == "arrived"
    assert process_processor.nav_state == step_processor.nav_state


def _combat_state(
    frame_id: int,
    timestamp: float,
    *,
    enemy: bool = False,
    low: bool = False,
) -> GameState:
    return GameState(
        frame_id=frame_id,
        timestamp=timestamp,
        character_moving=False,
        character_moving_frame_id=frame_id,
        enemy_present=enemy,
        enemy_present_frame_id=frame_id,
        health_low=low,
        screen_mode="IN_WORLD",
    )


def _combat_parity_states(config: CombatConfig, loadout: CombatLoadout) -> list[GameState]:
    assert loadout.sustain is not None
    states = [
        _combat_state(0, 0.0),
        _combat_state(1, config.opener_settle_seconds, enemy=True),
        _combat_state(2, config.opener_settle_seconds + 1 / 60, low=True),
    ]
    sustain_first = 3
    final_sustain = sustain_first + loadout.sustain.refresh_ticks
    states.extend(
        _combat_state(frame_id, config.opener_settle_seconds + (frame_id - 1) / 60, enemy=True)
        for frame_id in range(sustain_first, final_sustain + 1)
    )
    states.extend(
        _combat_state(frame_id, config.opener_settle_seconds + (frame_id - 1) / 60)
        for frame_id in (final_sustain + 1, final_sustain + 2)
    )
    return states


def test_combat_step_process_parity_across_opener_sustain_potion_and_terminal() -> None:
    config = replace(COMBAT_CONFIG, kill_verify_extra_ticks=1, max_engagements=1)
    loadout = LOADOUT
    states = _combat_parity_states(config, loadout)
    process_rig = combat_rig(config=config, loadout=loadout, latency=0, opener=True)
    process_rig.updater.states.extend(states)
    step_processor = CombatProcessor(
        updater=None,
        state_differ=diff,
        commands=process_rig.commands,
        loadout=loadout,
        config=config,
        latency_frames=0,
        potion_cooldown_seconds=COOLDOWN,
        run_opener=True,
    )
    services = {"capture": SimpleNamespace(fps=60.0)}
    actions = []

    for state in states:
        frame = StampedFrame(state.frame_id, state.timestamp, None)
        process_action = process_rig.processor.process(frame, services)
        step_action = step_processor.step(frame, state, services)
        actions.append(process_action)
        assert (
            process_action.payload if process_action is not None else None
        ) == (
            step_action.payload if step_action is not None else None
        )
        assert process_rig.processor.combat_state == step_processor.combat_state
        assert process_rig.processor.counters == step_processor.counters
        assert process_rig.processor.terminal_reason == step_processor.terminal_reason

    payloads = [action.payload for action in actions if action is not None]
    assert payloads[0] == process_rig.commands.get(loadout.opener[0])()
    assert process_rig.processor.counters.openers_sent == 1
    assert process_rig.processor.counters.engage_casts == 1
    assert process_rig.processor.counters.sustains_sent >= 2
    assert process_rig.processor.counters.potions_used == 1
    assert process_rig.processor.terminal_reason == "max_engagements"


def test_navigation_without_updater_step_works_and_process_raises() -> None:
    processor = _navigation_processor(None)
    state = _navigation_states()[0]
    assert processor.step(_frame(state.frame_id), state, {"capture": _FakeCapture(fps=60.0)}) is not None
    with pytest.raises(RuntimeError, match="process\\(\\) requires an updater; use step\\(\\)"):
        processor.process(_frame(state.frame_id + 1), {"capture": _FakeCapture(fps=60.0)})


def test_combat_without_updater_step_works_and_process_raises() -> None:
    rig = combat_rig()
    processor = CombatProcessor(
        updater=None,
        state_differ=diff,
        commands=rig.commands,
        loadout=rig.loadout,
        config=rig.config,
        latency_frames=6,
        potion_cooldown_seconds=COOLDOWN,
    )
    frame = StampedFrame(0, 0.0, None)
    assert processor.step(frame, _combat_state(0, 0.0), rig.services) is not None
    with pytest.raises(RuntimeError, match="process\\(\\) requires an updater; use step\\(\\)"):
        processor.process(StampedFrame(1, 1 / 60, None), rig.services)


def test_combat_step_checks_sustain_safety_on_first_call() -> None:
    rig = combat_rig(loadout=replace(LOADOUT, sustain=SustainSpec("sustain_a", 16)), fps=60)
    processor = CombatProcessor(
        updater=None,
        state_differ=diff,
        commands=rig.commands,
        loadout=rig.loadout,
        config=rig.config,
        latency_frames=6,
        potion_cooldown_seconds=COOLDOWN,
    )
    with pytest.raises(ValueError, match="refresh period"):
        processor.step(StampedFrame(0, 0.0, None), _combat_state(0, 0.0), rig.services)
