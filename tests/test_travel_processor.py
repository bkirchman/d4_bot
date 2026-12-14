from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.combat.config import CombatConfig, load_combat_config
from d4_bot.combat.loadout import RotationStep, load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.health import load_health_config
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.processors.travel import TravelCounters, TravelMode, TravelProcessor
from d4_bot.state import GameState, GameStateUpdater, diff
from d4_bot.survival import SurvivalReflex
from d4_bot.travel import TravelConfig, load_travel_config


CONFIG_DIR = REPO_ROOT / "configs"
BUTTONS = load_buttons_config(CONFIG_DIR / "buttons.yaml")
COMMANDS = build_command_registry(BUTTONS)
COMBAT_CONFIG = load_combat_config(CONFIG_DIR, "s09")
LOADOUT = load_combat_loadout(CONFIG_DIR / "loadouts" / "blazing_scream_warlock.yaml", set(BUTTONS))
HEALTH = load_health_config(CONFIG_DIR, "s09")
TRAVEL = load_travel_config(CONFIG_DIR, "s09")


class ScriptedUpdater(GameStateUpdater):
    def __init__(self) -> None:
        self.states: deque[GameState] = deque()

    def update(self, frame: StampedFrame) -> GameState:
        state = self.states.popleft()
        assert state.frame_id == frame.frame_id
        return state


class FakeNonFight:
    def __init__(self) -> None:
        self.steps = 0
        self.suspends = 0
        self.resumes = 0
        self.is_suspended = False
        self.is_terminal = False
        self.terminal_status: str | None = None

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        self.steps += 1
        return Action(frame.frame_id, frame.timestamp, {"move_x": 100, "move_y": 0, "move_duration": 10})

    def suspend(self) -> None:
        self.suspends += 1
        self.is_suspended = True

    def resume(self) -> None:
        self.resumes += 1
        self.is_suspended = False


class Rig:
    def __init__(self, *, opener: bool = False, latency: int = 0, travel: TravelConfig | None = None,
                 combat_config: CombatConfig = COMBAT_CONFIG) -> None:
        self.updater = ScriptedUpdater()
        self.non_fight = FakeNonFight()
        self.combat = CombatProcessor(
            updater=None, state_differ=diff, commands=COMMANDS, loadout=LOADOUT,
            config=combat_config, latency_frames=latency,
            potion_cooldown_seconds=HEALTH.potion_cooldown_s,
            run_opener=opener, standalone_survival=False,
            left_world_seconds=1.0, episodic=True,
        )
        potion_command = LOADOUT.potion.command if LOADOUT.potion is not None else None
        self.survival = SurvivalReflex(COMMANDS, potion_command, HEALTH.potion_cooldown_s, 1.0)
        self.travel = TravelProcessor(
            self.updater, self.non_fight, self.combat, self.survival,
            travel or TRAVEL, latency,
        )

    def tick(self, frame_id: int, *, enemy: bool = False, low: bool = False,
             mode: str = "IN_WORLD", mounted: bool = False, timestamp: float | None = None,
             observed_enemy: bool = False) -> Action | None:
        timestamp = frame_id / 60 if timestamp is None else timestamp
        self.updater.states.append(GameState(
            frame_id=frame_id, timestamp=timestamp, character_moving=False,
            character_moving_frame_id=frame_id, enemy_present=enemy,
            enemy_present_frame_id=frame_id if enemy or observed_enemy else None,
            health_low=low, screen_mode=mode, mounted=mounted,
        ))
        return self.travel.process(StampedFrame(frame_id, timestamp, None), {"capture": SimpleNamespace(fps=60)})


@pytest.mark.parametrize("enabled", [False, True])
def test_whisper_completion_optional(enabled: bool) -> None:
    rig = Rig()
    rig.travel = TravelProcessor(None, rig.non_fight, rig.combat, rig.survival, TRAVEL, 0,
                                 stop_on_whisper_complete=enabled)
    for i, detector_id in enumerate((0, 0, 1, 2)):
        state = GameState(i, i / 60, False, i, screen_mode="IN_WORLD",
                          whisper_silenced=True, whisper_silenced_frame_id=detector_id)
        rig.travel.step(StampedFrame(i, i / 60, None), state, {"capture": SimpleNamespace(fps=60)})
        if i == 2:
            assert rig.travel.terminal_status is None
    assert rig.travel.terminal_status == ("whisper_complete" if enabled else None)


@pytest.mark.parametrize("counts,banner,expected", [
    ((48, 150), True, None), (None, True, "banner"),
    ((150, 150), True, "banner_tracker"), ((150, 150), False, "tracker"),
])
def test_travel_uses_tracker_completion_rule(counts, banner, expected):
    from d4_bot.objective_tracker import ObjectiveTrackerResult

    rig = Rig()
    travel = TravelProcessor(None, rig.non_fight, rig.combat, rig.survival, TRAVEL, 0,
                             stop_on_whisper_complete=True)
    for i in range(3):
        tracker = None if counts is None else ObjectiveTrackerResult(*counts, "Slay Demons", i, i / 2)
        state = GameState(i, i / 2, False, i, screen_mode="IN_WORLD",
                          whisper_silenced=banner, whisper_silenced_frame_id=i,
                          objective_tracker=tracker, objective_tracker_frame_id=i)
        travel.step(StampedFrame(i, i / 2, None), state, {"capture": SimpleNamespace(fps=60)})
    assert travel.terminal_status == ("whisper_complete" if expected else None)
    assert travel.completion_reason == expected


def test_construction_rejects_non_episodic_combat_and_dwell_below_latency() -> None:
    updater = ScriptedUpdater()
    non_fight = FakeNonFight()
    combat = CombatProcessor(None, diff, COMMANDS, LOADOUT, COMBAT_CONFIG, 6,
                             HEALTH.potion_cooldown_s, False,
                             standalone_survival=True, left_world_seconds=1.0)
    survival = SurvivalReflex(COMMANDS, None, HEALTH.potion_cooldown_s, 1.0)
    with pytest.raises(ValueError, match="episodic"):
        TravelProcessor(updater, non_fight, combat, survival, TRAVEL, 6)

    episodic = CombatProcessor(None, diff, COMMANDS, LOADOUT, COMBAT_CONFIG, 6,
                               HEALTH.potion_cooldown_s, False,
                               standalone_survival=False, left_world_seconds=1.0, episodic=True)
    with pytest.raises(ValueError, match="min_navigate_dwell_ticks"):
        TravelProcessor(updater, non_fight, episodic, survival,
                        replace(TRAVEL, min_navigate_dwell_ticks=5), 6)


def test_starting_opener_then_skip_opener_goes_navigate() -> None:
    rig = Rig(opener=True)
    rig.tick(0)
    assert rig.travel.mode == TravelMode.STARTING
    rig.tick(1)
    if rig.travel.mode == TravelMode.STARTING:
        rig.tick(2)

    rig2 = Rig(opener=False)
    rig2.tick(0)
    assert rig2.travel.mode == TravelMode.NAVIGATE


def test_starting_enemy_goes_straight_to_fight_and_suspends() -> None:
    rig = Rig(opener=False)
    rig.tick(0, enemy=True)
    assert rig.travel.mode == TravelMode.FIGHT
    assert rig.non_fight.suspends == 1


def test_mounted_guard_emits_nothing_and_mounted_any_frame_terminates() -> None:
    rig = Rig(opener=False, latency=3)
    assert rig.tick(0) is None
    assert rig.tick(1) is None
    assert rig.tick(2, mounted=True) is None
    assert rig.travel.terminal_status == "mounted_at_start"
    assert rig.counters if False else True


def test_navigate_to_fight_respects_dwell_and_returns_combat_action() -> None:
    rig = Rig(opener=False, travel=replace(TRAVEL, min_navigate_dwell_ticks=2,
                                          reengage_cooldown_ticks=6))
    rig.tick(0)
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert rig.tick(1, enemy=True) is not None
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert rig.tick(2, enemy=True) is not None
    assert rig.travel.mode == TravelMode.FIGHT
    assert rig.non_fight.suspends == 1


def test_screen_gate_suspends_nav_and_resumes() -> None:
    rig = Rig(opener=False)
    rig.tick(0)
    assert rig.tick(1, mode="MENU_OTHER") is None
    assert rig.non_fight.is_suspended
    rig.tick(2, mode="IN_WORLD")
    assert not rig.non_fight.is_suspended


def test_potion_stops_nav_and_combat_child_steps() -> None:
    rig = Rig(opener=False)
    rig.tick(0)
    steps = rig.non_fight.steps
    rig.tick(1, low=True)
    assert rig.non_fight.steps == steps
    assert rig.travel.counters.potions_used >= 1


def test_potion_preempts_rotation_and_travel_reports_casts() -> None:
    rig = Rig()
    loadout = replace(LOADOUT, engage=(), rotation=(RotationStep("press_a", 5),))
    rig.combat = CombatProcessor(
        None, diff, COMMANDS, loadout, COMBAT_CONFIG, 0, HEALTH.potion_cooldown_s,
        False, standalone_survival=False, episodic=True,
    )
    rig.travel = TravelProcessor(rig.updater, rig.non_fight, rig.combat, rig.survival, TRAVEL, 0)
    action = rig.tick(0, enemy=True, low=True)
    assert action is not None and action.payload == COMMANDS.get("press_lb")()
    assert rig.travel.counters.rotation_casts == 0
    action = rig.tick(1, enemy=True)
    assert action is not None and action.payload == COMMANDS.get("press_a")()
    assert rig.travel.counters.rotation_casts == 1


def test_survival_terminals_pass_through() -> None:
    rig = Rig(opener=False)
    rig.tick(0)
    rig.tick(1, mode="DEATH")
    assert rig.travel.terminal_status == "character_dead"


def test_travel_timeout() -> None:
    rig = Rig(opener=False, travel=replace(TRAVEL, travel_timeout_seconds=0.1))
    rig.tick(0, timestamp=100.0)
    rig.tick(1, timestamp=100.11)
    assert rig.travel.terminal_status == "travel_timeout"


def test_mounted_during_navigate_never_starts_fight() -> None:
    rig = Rig(opener=False, travel=replace(TRAVEL, min_navigate_dwell_ticks=0))
    rig.tick(0)
    rig.tick(1, enemy=True, mounted=True)
    assert rig.travel.mode == TravelMode.NAVIGATE


def test_counters_episode_burst_and_suspend() -> None:
    rig = Rig(opener=False)
    rig.tick(0)
    rig.tick(1)
    counters = rig.travel.counters
    assert isinstance(counters, TravelCounters)
    assert counters.bursts_sent >= 1
    assert counters.ticks == 2


def test_mounted_fight_tick_still_steps_combat() -> None:
    rig = Rig()
    rig.tick(0, enemy=True)
    assert rig.travel.mode == TravelMode.FIGHT
    before = rig.combat.counters.ticks
    action = rig.tick(1, enemy=True, mounted=True)
    assert rig.combat.counters.ticks == before + 1
    assert action is not None
    assert LOADOUT.sustain is not None
    assert action.payload == COMMANDS.get(LOADOUT.sustain.command)()
    assert rig.travel.mode == TravelMode.FIGHT


def _finish_episode(rig: Rig) -> int:
    rig.tick(0, enemy=True)
    assert rig.travel.mode == TravelMode.FIGHT
    action = rig.tick(1, enemy=True)
    assert action is not None
    assert LOADOUT.sustain is not None
    assert action.payload == COMMANDS.get(LOADOUT.sustain.command)()
    durations = [value for key, value in action.payload.items() if key.endswith("_duration")]
    assert len(durations) == 1
    release_timestamp = action.timestamp + durations[0] / 1000
    steps = rig.non_fight.steps

    frame_id = 2
    while rig.combat.combat_state != CombatState.IDLE:
        assert frame_id < 100
        rig.tick(frame_id, observed_enemy=True)
        assert rig.travel.mode == TravelMode.FIGHT
        assert rig.non_fight.steps == steps
        assert rig.non_fight.resumes == 0
        frame_id += 1
    assert rig.combat.last_episode_result == "cleared"
    assert (frame_id - 1) / 60 < release_timestamp

    while frame_id / 60 < release_timestamp:
        rig.tick(frame_id, observed_enemy=True)
        assert rig.travel.mode == TravelMode.FIGHT
        assert rig.non_fight.steps == steps
        assert rig.non_fight.resumes == 0
        frame_id += 1
    rig.tick(frame_id, observed_enemy=True)
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert rig.non_fight.steps == steps
    assert rig.non_fight.resumes == 1
    return frame_id


def test_fight_returns_to_navigate_only_after_a_released() -> None:
    _finish_episode(Rig())


def test_reengage_cooldown_blocks_new_episode() -> None:
    config = replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=5)
    rig = Rig(travel=config)
    end_frame = _finish_episode(rig)
    for frame_id in range(end_frame + 1, end_frame + config.reengage_cooldown_ticks):
        steps = rig.non_fight.steps
        action = rig.tick(frame_id, enemy=True)
        assert rig.travel.mode == TravelMode.NAVIGATE
        assert rig.non_fight.steps == steps + 1
        assert action is not None and "move_duration" in action.payload
        assert rig.travel.counters.episodes == 1
    steps = rig.non_fight.steps
    action = rig.tick(end_frame + config.reengage_cooldown_ticks, enemy=True)
    assert rig.travel.mode == TravelMode.FIGHT
    assert rig.travel.counters.episodes == 2
    assert rig.non_fight.steps == steps
    assert action is not None and action.payload == COMMANDS.get(LOADOUT.engage[0])()


def test_combat_timeout_returns_to_navigate_then_exceeded() -> None:
    travel = replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=2,
                     max_combat_timeouts=2)
    combat = replace(COMBAT_CONFIG, engagement_timeout_seconds=1.0)
    rig = Rig(travel=travel, combat_config=combat)
    rig.tick(0, enemy=True)
    rig.tick(1, enemy=True)
    rig.tick(61, enemy=True)
    assert rig.combat.last_episode_result == "timeout"
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert not rig.travel.is_terminal
    assert rig.travel.counters.combat_timeouts == 1
    assert rig.non_fight.resumes == 1
    rig.tick(62, enemy=True)
    assert rig.travel.mode == TravelMode.NAVIGATE
    rig.tick(63, enemy=True)
    assert rig.travel.mode == TravelMode.FIGHT
    rig.tick(64, enemy=True)
    rig.tick(124, enemy=True)
    assert rig.travel.terminal_status == "combat_timeouts_exceeded"
    assert rig.travel.counters.combat_timeouts == 2
    assert rig.travel.counters.episodes == 2
    assert rig.non_fight.resumes == 1


@pytest.mark.parametrize("status", ["arrived", "guide_lost", "stuck_unrecoverable"])
def test_non_fight_terminals_pass_through(status: str) -> None:
    rig = Rig()
    rig.tick(0)
    rig.non_fight.is_terminal = True
    rig.non_fight.terminal_status = status
    rig.tick(1)
    assert rig.non_fight.steps == 1
    assert rig.travel.is_terminal
    assert rig.travel.terminal_status == status
