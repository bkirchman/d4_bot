from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from framework.interfaces import Action, StampedFrame

from d4_bot.processors.combat import CombatState
from d4_bot.processors.travel import TravelMode, TravelProcessor
from d4_bot.state import GameState
from test_travel_processor import COMMANDS, COMBAT_CONFIG, LOADOUT, TRAVEL, FakeNonFight, Rig


SERVICES = {"capture": SimpleNamespace(fps=60)}
TRAVEL_CONFIG = replace(TRAVEL, min_navigate_dwell_ticks=2, reengage_cooldown_ticks=2)
COMBAT_CONFIG_FAST = replace(COMBAT_CONFIG, opener_settle_seconds=0, kill_verify_extra_ticks=1)


def _state(frame_id: int, *, enemy: bool = False, observed_enemy: bool = False,
           low: bool = False, mode: str = "IN_WORLD") -> GameState:
    return GameState(
        frame_id=frame_id,
        timestamp=frame_id / 60,
        character_moving=False,
        character_moving_frame_id=frame_id,
        enemy_present=enemy,
        enemy_present_frame_id=frame_id if enemy or observed_enemy else None,
        health_low=low,
        screen_mode=mode,
    )


def test_travel_step_process_parity_through_release_and_arrival() -> None:
    process_rig = Rig(opener=True, latency=2, travel=TRAVEL_CONFIG, combat_config=COMBAT_CONFIG_FAST)
    step_rig = Rig(opener=True, latency=2, travel=TRAVEL_CONFIG, combat_config=COMBAT_CONFIG_FAST)
    step_rig.travel = TravelProcessor(
        None, step_rig.non_fight, step_rig.combat, step_rig.survival, TRAVEL_CONFIG, 2,
    )

    def tick(frame_id: int, *, enemy: bool = False, observed_enemy: bool = False,
             low: bool = False, mode: str = "IN_WORLD") -> Action | None:
        state = _state(frame_id, enemy=enemy, observed_enemy=observed_enemy, low=low, mode=mode)
        frame = StampedFrame(frame_id, state.timestamp, None)
        process_rig.updater.states.append(state)
        process_action = process_rig.travel.process(frame, SERVICES)
        step_action = step_rig.travel.step(frame, state, SERVICES)
        assert process_action == step_action
        assert process_rig.travel.mode == step_rig.travel.mode
        assert process_rig.travel.counters == step_rig.travel.counters
        assert process_rig.travel.terminal_status == step_rig.travel.terminal_status
        assert process_rig.travel.latest_state == step_rig.travel.latest_state
        assert process_rig.combat.counters == step_rig.combat.counters
        return process_action

    assert tick(0) is None
    assert tick(1) is None
    opener = tick(2)
    assert opener is not None
    assert opener.payload == COMMANDS.get(LOADOUT.opener[0])()
    assert process_rig.travel.mode == TravelMode.STARTING
    tick(3)
    assert process_rig.travel.mode == TravelMode.NAVIGATE
    assert tick(4, low=True) is not None
    assert process_rig.travel.counters.potions_used == 1
    assert tick(5, mode="MENU_OTHER") is None
    assert process_rig.non_fight.is_suspended and step_rig.non_fight.is_suspended
    tick(6)
    assert not process_rig.non_fight.is_suspended and not step_rig.non_fight.is_suspended
    tick(7, enemy=True)
    assert process_rig.travel.mode == TravelMode.FIGHT
    sustain = tick(8, enemy=True)
    assert sustain is not None and LOADOUT.sustain is not None
    assert sustain.payload == COMMANDS.get(LOADOUT.sustain.command)()
    durations = [value for key, value in sustain.payload.items() if key.endswith("_duration")]
    assert len(durations) == 1
    release_timestamp = sustain.timestamp + durations[0] / 1000

    frame_id = 9
    while process_rig.combat.combat_state != CombatState.IDLE:
        assert frame_id < 200
        tick(frame_id, observed_enemy=True)
        assert process_rig.travel.mode == TravelMode.FIGHT
        frame_id += 1
    assert frame_id / 60 < release_timestamp
    while frame_id / 60 < release_timestamp:
        tick(frame_id, observed_enemy=True)
        assert process_rig.travel.mode == TravelMode.FIGHT
        frame_id += 1
    tick(frame_id, observed_enemy=True)
    assert process_rig.travel.mode == TravelMode.NAVIGATE
    assert process_rig.travel.counters.engagements == 1
    assert process_rig.non_fight.resumes == step_rig.non_fight.resumes == 2

    process_rig.non_fight.is_terminal = step_rig.non_fight.is_terminal = True
    process_rig.non_fight.terminal_status = step_rig.non_fight.terminal_status = "arrived"
    tick(frame_id + 1)
    assert process_rig.travel.terminal_status == "arrived"

    state = _state(frame_id + 2)
    frame = StampedFrame(state.frame_id, state.timestamp, None)
    before = process_rig.travel.counters
    assert process_rig.travel.process(frame, SERVICES) is None
    assert step_rig.travel.step(frame, state, SERVICES) is None
    assert process_rig.travel.counters == step_rig.travel.counters == before
    assert process_rig.travel.latest_state == step_rig.travel.latest_state != state


def test_travel_process_without_updater_raises() -> None:
    rig = Rig()
    processor = TravelProcessor(None, rig.non_fight, rig.combat, rig.survival, TRAVEL, 0)
    state = _state(0)
    frame = StampedFrame(state.frame_id, state.timestamp, None)
    with pytest.raises(RuntimeError) as error:
        processor.process(frame, SERVICES)
    assert str(error.value) == (
        "process() requires an updater; use step() when the caller owns the GameStateUpdater"
    )
    assert processor.counters.ticks == 0
    assert processor.latest_state is None
    terminal_state = _state(0, mode="DEATH")
    assert processor.step(frame, terminal_state, SERVICES) is None
    assert processor.terminal_status == "character_dead"
    assert processor.process(frame, SERVICES) is None


def test_shared_combat_and_survival_across_trips() -> None:
    rig = Rig(opener=True, latency=2, travel=TRAVEL_CONFIG, combat_config=COMBAT_CONFIG_FAST)
    assert rig.tick(0) is None
    assert rig.tick(1) is None
    opener = rig.tick(2)
    assert opener is not None and opener.payload == COMMANDS.get(LOADOUT.opener[0])()
    rig.tick(3)
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert rig.tick(4, low=True) is not None
    assert rig.travel.counters.potions_used == 1
    rig.tick(5, enemy=True)
    assert rig.travel.mode == TravelMode.FIGHT
    sustain = rig.tick(6, enemy=True)
    assert sustain is not None and LOADOUT.sustain is not None
    assert sustain.payload == COMMANDS.get(LOADOUT.sustain.command)()

    frame_id = 7
    while rig.travel.mode == TravelMode.FIGHT:
        assert frame_id < 200
        rig.tick(frame_id, observed_enemy=True)
        frame_id += 1
    assert rig.combat.last_episode_result == "cleared"
    assert rig.travel.counters.engagements == 1
    rig.non_fight.is_terminal = True
    rig.non_fight.terminal_status = "arrived"
    rig.tick(frame_id)
    assert rig.travel.terminal_status == "arrived"
    openers = rig.combat.counters.openers_sent
    engagements = rig.travel.counters.engagements
    assert openers == 1 and engagements == 1

    second_non_fight = FakeNonFight()
    second = TravelProcessor(None, second_non_fight, rig.combat, rig.survival, TRAVEL_CONFIG, 2)
    for next_id in (frame_id + 1, frame_id + 2):
        state = _state(next_id)
        assert second.step(StampedFrame(next_id, state.timestamp, None), state, SERVICES) is None
        assert second.mode == TravelMode.STARTING
    next_id = frame_id + 3
    state = _state(next_id)
    assert second.step(StampedFrame(next_id, state.timestamp, None), state, SERVICES) is None
    assert second.mode == TravelMode.NAVIGATE
    assert rig.combat.counters.openers_sent == openers
    assert second.counters.engagements == engagements
    assert second.counters.episodes == 0
    next_id += 1
    state = _state(next_id, low=True)
    action = second.step(StampedFrame(next_id, state.timestamp, None), state, SERVICES)
    assert action is not None and "move_duration" in action.payload
    assert second.counters.potions_used == 1

    next_id += 1
    state = _state(next_id, enemy=True)
    second.step(StampedFrame(next_id, state.timestamp, None), state, SERVICES)
    assert second.mode == TravelMode.FIGHT
    next_id += 1
    state = _state(next_id, enemy=True)
    second.step(StampedFrame(next_id, state.timestamp, None), state, SERVICES)
    next_id += 1
    while second.mode == TravelMode.FIGHT:
        assert next_id < 400
        state = _state(next_id, observed_enemy=True)
        second.step(StampedFrame(next_id, state.timestamp, None), state, SERVICES)
        next_id += 1
    assert second.counters.engagements == engagements + 1
    assert rig.combat.counters.openers_sent == openers
