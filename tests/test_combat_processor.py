from __future__ import annotations

from collections import deque
from dataclasses import FrozenInstanceError, dataclass, replace
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.combat.config import CombatConfig, load_combat_config
from d4_bot.combat.loadout import CombatLoadout, PotionSpec, RotationStep, SustainSpec, load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors.minimap_enemy_dots import ClusterBearing, MinimapEnemyDotsResult
from d4_bot.detectors.interact_prompt import InteractPromptResult
from d4_bot.health import load_health_config
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.state import GameState, GameStateUpdater, StateDiff, diff


CONFIG_DIR = REPO_ROOT / "configs"
BUTTONS = load_buttons_config(CONFIG_DIR / "buttons.yaml")
CONFIG = load_combat_config(CONFIG_DIR, "s09")
LOADOUT = load_combat_loadout(CONFIG_DIR / "loadouts" / "blazing_scream_warlock.yaml", set(BUTTONS))
PALADIN = load_combat_loadout(CONFIG.loadout_path, set(BUTTONS))
MELEE_ONLY = replace(PALADIN, engage=(), rotation=(), sustain=SustainSpec("sustain_a", 15), melee_reach_px=12)
COOLDOWN = load_health_config(CONFIG_DIR, "s09").potion_cooldown_s


class ScriptedUpdater(GameStateUpdater):
    def __init__(self) -> None:
        self.states: deque[GameState] = deque()

    def update(self, frame: StampedFrame) -> GameState:
        state = self.states.popleft()
        assert state.frame_id == frame.frame_id
        return state


@dataclass
class Rig:
    processor: CombatProcessor
    updater: ScriptedUpdater
    commands: CommandRegistry
    config: CombatConfig
    loadout: CombatLoadout
    services: dict[str, Any]
    diffs: list[tuple[GameState | None, GameState]]

    def tick(
        self, frame_id: int, *, timestamp: float | None = None,
        enemy: bool = False, nearby: bool = False, low: bool = False, mode: str = "IN_WORLD",
        origin: int | None = None, health: float | None = None, health_status: str | None = None,
    ) -> Action | None:
        timestamp = frame_id / self.services["capture"].fps if timestamp is None else timestamp
        self.updater.states.append(GameState(
            frame_id=frame_id, timestamp=timestamp,
            character_moving=False, character_moving_frame_id=frame_id,
            enemy_present=enemy, enemy_present_frame_id=frame_id,
            enemy_nearby=nearby, enemy_nearby_frame_id=frame_id if origin is None else origin,
            health_low=low, screen_mode=mode,
            health_fill_fraction=health, health_liquid_found=health is not None,
            health_fill_frame_id=frame_id if health is not None else None,
            health_status=health_status if health_status is not None else ("OK" if health is not None else "UNKNOWN"),
        ))
        return self.processor.process(StampedFrame(frame_id, timestamp, None), self.services)

    def expect(self, action: Action | None, command: str, frame_id: int | None = None) -> None:
        assert action is not None
        assert action.payload == self.commands.get(command)()
        if frame_id is not None:
            assert action.frame_id == frame_id


def _rig(
    *, config: CombatConfig = CONFIG, loadout: CombatLoadout = LOADOUT,
    latency: int = 6, cooldown: float = COOLDOWN, opener: bool = False, fps: float = 60,
) -> Rig:
    updater = ScriptedUpdater()
    commands = build_command_registry(BUTTONS)
    diffs: list[tuple[GameState | None, GameState]] = []

    def state_differ(previous: GameState | None, current: GameState) -> StateDiff:
        diffs.append((previous, current))
        return diff(previous, current)

    processor = CombatProcessor(updater, state_differ, commands, loadout, config, latency, cooldown, opener)
    return Rig(processor, updater, commands, config, loadout, {"capture": SimpleNamespace(fps=fps)}, diffs)


def _sustain(rig: Rig) -> SustainSpec:
    assert rig.loadout.sustain is not None
    return rig.loadout.sustain


def _begin(rig: Rig) -> None:
    assert rig.tick(0) is None
    rig.expect(rig.tick(1, enemy=True), rig.loadout.engage[0], 1)
    rig.expect(rig.tick(2, enemy=True), _sustain(rig).command, 2)


def test_start_opener_once_and_settle_ignores_enemies_and_potions() -> None:
    rig = _rig(opener=True)
    rig.expect(rig.tick(0, low=True, enemy=True), LOADOUT.opener[0], 0)
    assert rig.processor.combat_state == CombatState.START
    assert rig.tick(1, timestamp=CONFIG.opener_settle_seconds / 2, enemy=True, low=True) is None
    assert rig.processor.combat_state == CombatState.START
    assert rig.tick(2, timestamp=CONFIG.opener_settle_seconds - 0.01) is None
    assert rig.tick(3, timestamp=CONFIG.opener_settle_seconds) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.counters.openers_sent == 1
    assert rig.processor.counters.potions_used == 0
    assert rig.processor.status == "running"
    assert rig.processor.terminal_reason is None


@pytest.mark.parametrize("opener,loadout", [(False, LOADOUT), (True, replace(LOADOUT, opener=()))])
def test_start_without_opener_enters_idle_immediately(opener: bool, loadout: CombatLoadout) -> None:
    rig = _rig(opener=opener, loadout=loadout)
    assert rig.tick(0) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.counters.openers_sent == 0


def test_multiple_openers_settle_from_last_emission_and_fifo_engage_order() -> None:
    loadout = replace(LOADOUT, opener=("press_rb", "press_x"), engage=("press_left_trigger", "press_y"))
    rig = _rig(loadout=loadout, opener=True)
    rig.expect(rig.tick(0, timestamp=0), "press_rb")
    rig.expect(rig.tick(1, timestamp=1), "press_x")
    assert rig.tick(2, timestamp=CONFIG.opener_settle_seconds) is None
    assert rig.processor.combat_state == CombatState.START
    rig.expect(rig.tick(3, timestamp=1 + CONFIG.opener_settle_seconds, enemy=True, low=True), "press_lb")
    rig.expect(rig.tick(4, timestamp=1 + CONFIG.opener_settle_seconds, enemy=True), "press_left_trigger")
    rig.expect(rig.tick(5, timestamp=1 + CONFIG.opener_settle_seconds, enemy=True), "press_y")
    rig.expect(rig.tick(6, timestamp=1 + CONFIG.opener_settle_seconds, enemy=True), _sustain(rig).command)
    assert rig.processor.counters.openers_sent == 2
    assert rig.processor.counters.engage_casts == 2


@pytest.mark.parametrize("refresh_ticks", [LOADOUT.sustain.refresh_ticks if LOADOUT.sustain else 15, 7])
def test_engage_once_then_sustain_and_configured_refresh(refresh_ticks: int) -> None:
    rig = _rig(loadout=replace(LOADOUT, sustain=SustainSpec("sustain_a", refresh_ticks)))
    _begin(rig)
    assert rig.tick(2 + refresh_ticks - 1, enemy=True) is None
    rig.expect(rig.tick(2 + refresh_ticks, enemy=True), _sustain(rig).command)
    assert rig.processor.counters.engage_casts == 1
    assert rig.processor.counters.sustains_sent == 2
    assert rig.processor.counters.engagements == 0


def test_flicker_does_not_recast_or_count_and_keeps_refreshing() -> None:
    rig = _rig()
    _begin(rig)
    refresh = _sustain(rig).refresh_ticks
    rig.expect(rig.tick(2 + refresh), _sustain(rig).command)
    assert rig.processor.combat_state == CombatState.KILL_VERIFY
    assert rig.tick(2 + refresh + 4, enemy=True) is None
    assert rig.processor.combat_state == CombatState.ATTACKING
    rig.expect(rig.tick(2 + refresh * 2, enemy=True), _sustain(rig).command)
    assert rig.processor.counters.engagements == 0
    assert rig.processor.counters.engage_casts == 1


def test_nearby_only_starts_and_bar_flicker_keeps_attacking_and_sustaining() -> None:
    rig = _rig()
    assert rig.tick(0) is None
    rig.expect(rig.tick(1, nearby=True), LOADOUT.engage[0])
    rig.expect(rig.tick(2, enemy=True, nearby=True), _sustain(rig).command)
    refresh = _sustain(rig).refresh_ticks
    rig.expect(rig.tick(2 + refresh, nearby=True), _sustain(rig).command)
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.engage_casts == 1
    assert rig.processor.counters.engagements == 0


def test_both_signals_absent_for_full_window_ends_nearby_engagement() -> None:
    rig = _rig()
    rig.tick(0)
    rig.tick(1, nearby=True)
    rig.tick(2, nearby=True)
    rig.tick(3)
    assert rig.processor.combat_state == CombatState.KILL_VERIFY
    end = 3 + 6 + CONFIG.kill_verify_extra_ticks
    rig.tick(end - 1)
    assert rig.processor.counters.engagements == 0
    rig.tick(end)
    assert rig.processor.counters.engagements == 1


def test_kill_verify_waits_for_origin_frame_not_current_tick() -> None:
    rig = _rig()
    rig.tick(0)
    rig.tick(1, nearby=True)
    rig.tick(2, nearby=True)
    rig.tick(3)
    end = 3 + 6 + CONFIG.kill_verify_extra_ticks
    state = GameState(
        frame_id=end, timestamp=end / 60, character_moving=False, character_moving_frame_id=end,
        enemy_present_frame_id=3, enemy_nearby_frame_id=3,
    )
    rig.updater.states.append(state)
    rig.processor.process(StampedFrame(end, end / 60, None), rig.services)
    assert rig.processor.counters.engagements == 0
    rig.tick(end + 1)
    assert rig.processor.counters.engagements == 1


@pytest.mark.parametrize("latency", [2, 7])
@pytest.mark.parametrize("extra", [0, 19])
def test_exact_latency_plus_extra_kill_window_and_new_engagement(latency: int, extra: int) -> None:
    rig = _rig(latency=latency, config=replace(CONFIG, kill_verify_extra_ticks=extra))
    _begin(rig)
    start = 3
    assert rig.tick(start) is None
    assert rig.processor.combat_state == CombatState.KILL_VERIFY
    before = start + latency + extra - 1
    action = rig.tick(before)
    if action is not None:
        rig.expect(action, _sustain(rig).command)
    assert rig.processor.counters.engagements == 0
    end = start + latency + extra
    assert rig.tick(end) is None
    assert rig.processor.counters.engagements == 1
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.tick(end + 1) is None
    rig.expect(rig.tick(end + 2, enemy=True), LOADOUT.engage[0])
    rig.expect(rig.tick(end + 3, enemy=True), _sustain(rig).command)
    assert rig.processor.counters.engage_casts == 2


def test_zero_kill_window_finishes_on_first_absent_tick() -> None:
    rig = _rig(latency=0, config=replace(CONFIG, kill_verify_extra_ticks=0))
    _begin(rig)
    assert rig.tick(3) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.counters.engagements == 1


def test_idle_potion_cooldown_uses_timestamp_not_frames() -> None:
    rig = _rig(config=replace(CONFIG, idle_clear_seconds=COOLDOWN * 4))
    rig.expect(rig.tick(0, timestamp=0, low=True), "press_lb")
    assert rig.tick(100, timestamp=COOLDOWN - 0.01, low=True) is None
    rig.expect(rig.tick(101, timestamp=COOLDOWN, low=True), "press_lb")
    assert rig.processor.counters.potions_used == 2
    assert rig.processor.combat_state == CombatState.IDLE


def test_attacking_potion_preserves_sustain_schedule_and_obeys_cooldown() -> None:
    rig = _rig()
    _begin(rig)
    rig.expect(rig.tick(3, enemy=True, low=True), "press_lb")
    assert rig.tick(4, enemy=True, low=True) is None
    rig.expect(rig.tick(2 + _sustain(rig).refresh_ticks, enemy=True), _sustain(rig).command)
    rig.expect(rig.tick(100, timestamp=3 / 60 + COOLDOWN, enemy=True, low=True), "press_lb")
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.potions_used == 2


def test_potion_priority_defers_due_sustain_until_next_tick() -> None:
    rig = _rig()
    _begin(rig)
    due = 2 + _sustain(rig).refresh_ticks
    rig.expect(rig.tick(due, enemy=True, low=True), "press_lb")
    assert rig.processor.counters.sustains_sent == 1
    rig.expect(rig.tick(due + 1, enemy=True, low=True), _sustain(rig).command)
    assert rig.processor.counters.sustains_sent == 2
    assert rig.processor.counters.potions_used == 1


def test_no_potion_never_emits_one_in_idle_or_attacking() -> None:
    rig = _rig(loadout=replace(LOADOUT, potion=None))
    assert rig.tick(0, low=True) is None
    rig.expect(rig.tick(1, enemy=True, low=True), LOADOUT.engage[0])
    rig.expect(rig.tick(2, enemy=True, low=True), _sustain(rig).command)
    assert rig.tick(3, enemy=True, low=True) is None
    assert rig.processor.counters.potions_used == 0


def test_no_sustain_keeps_opener_engage_potion_and_kill_counting() -> None:
    rig = _rig(loadout=replace(LOADOUT, sustain=None), opener=True)
    rig.expect(rig.tick(0), LOADOUT.opener[0])
    rig.expect(rig.tick(1, timestamp=CONFIG.opener_settle_seconds, enemy=True), LOADOUT.engage[0])
    rig.expect(rig.tick(2, timestamp=CONFIG.opener_settle_seconds, enemy=True, low=True), "press_lb")
    assert rig.tick(3, timestamp=CONFIG.opener_settle_seconds) is None
    assert rig.tick(3 + 6 + CONFIG.kill_verify_extra_ticks, timestamp=CONFIG.opener_settle_seconds) is None
    assert rig.processor.counters.engagements == 1
    assert rig.processor.counters.sustains_sent == 0


def test_idle_clear_exact_threshold_and_timer_restarts_after_fight() -> None:
    rig = _rig()
    assert rig.tick(0, timestamp=5) is None
    assert rig.tick(1, timestamp=5 + CONFIG.idle_clear_seconds - 0.01) is None
    assert rig.tick(2, timestamp=5 + CONFIG.idle_clear_seconds) is None
    assert rig.processor.status == "combat_clear"
    assert rig.processor.is_terminal

    rig = _rig()
    _begin(rig)
    rig.tick(3)
    end = 3 + 6 + CONFIG.kill_verify_extra_ticks
    assert rig.tick(end, timestamp=CONFIG.idle_clear_seconds) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.tick(end + 1, timestamp=CONFIG.idle_clear_seconds * 2 - 0.01) is None
    assert not rig.processor.is_terminal
    assert rig.tick(end + 2, timestamp=CONFIG.idle_clear_seconds * 2) is None
    assert rig.processor.status == "combat_clear"


@pytest.mark.parametrize("verify", [False, True])
def test_timeout_preserves_start_across_flicker_and_stops_all_emissions(verify: bool) -> None:
    rig = _rig()
    _begin(rig)
    if verify:
        rig.tick(3)
    start = 1 / 60
    action = rig.tick(4, timestamp=start + CONFIG.engagement_timeout_seconds - 0.01, enemy=True)
    if action is not None:
        rig.expect(action, _sustain(rig).command)
    assert not rig.processor.is_terminal
    assert rig.tick(5, timestamp=start + CONFIG.engagement_timeout_seconds, enemy=True, low=True) is None
    assert rig.processor.status == "combat_timeout"
    snapshot = rig.processor.counters
    for frame_id in range(6, 10):
        assert rig.tick(frame_id, timestamp=start + CONFIG.engagement_timeout_seconds + 1, enemy=True, low=True) is None
    assert rig.processor.counters.sustains_sent == snapshot.sustains_sent
    assert rig.processor.counters.potions_used == snapshot.potions_used


@pytest.mark.parametrize("phase", ["start", "idle", "attacking", "sustaining", "kill_verify"])
def test_death_in_any_phase_emits_nothing_and_discards_pending(phase: str) -> None:
    loadout = replace(LOADOUT, engage=("press_left_trigger", "press_x"))
    rig = _rig(loadout=loadout, opener=phase == "start")
    if phase == "idle":
        rig.tick(0)
    elif phase in ("attacking", "sustaining", "kill_verify"):
        rig.tick(0)
        rig.tick(1, enemy=True)
        if phase == "kill_verify":
            rig.tick(2)
        elif phase == "sustaining":
            rig.tick(2, enemy=True)
            rig.expect(rig.tick(3, enemy=True), _sustain(rig).command)
    assert rig.tick(4, enemy=True, low=True, mode="DEATH") is None
    assert rig.processor.status == "character_dead"
    assert rig.processor.terminal_reason == "character_dead"
    assert rig.processor.combat_state == CombatState.TERMINAL
    assert rig.tick(5, enemy=True, low=True) is None


@pytest.mark.parametrize("maximum,engagements", [(2, 2), (None, 12)])
def test_maximum_engagements_and_unlimited(maximum: int | None, engagements: int) -> None:
    rig = _rig(config=replace(CONFIG, max_engagements=maximum))
    rig.tick(0)
    frame_id = 1
    for count in range(1, engagements + 1):
        rig.expect(rig.tick(frame_id, enemy=True), LOADOUT.engage[0])
        rig.expect(rig.tick(frame_id + 1, enemy=True), _sustain(rig).command)
        rig.tick(frame_id + 2)
        end = frame_id + 2 + 6 + CONFIG.kill_verify_extra_ticks
        assert rig.tick(end) is None
        assert rig.processor.counters.engagements == count
        assert rig.processor.is_terminal == (maximum is not None and count >= maximum)
        frame_id = end + 1
    if maximum is not None:
        assert rig.processor.status == "max_engagements"
        assert rig.tick(frame_id, enemy=True, low=True) is None
    else:
        assert rig.processor.status == "running"


def test_real_sustain_safety_boundary_and_single_first_tick_check() -> None:
    rig = _rig()
    assert rig.tick(0) is None
    assert rig.processor.combat_state == CombatState.IDLE
    rig.services["capture"].fps = 1
    rig.expect(rig.tick(1, enemy=True), LOADOUT.engage[0])


@pytest.mark.parametrize("fps,refresh", [(60, 16), (30, 15)])
def test_sustain_safety_rejects_refresh_over_half_duration(fps: float, refresh: int) -> None:
    rig = _rig(fps=fps, loadout=replace(LOADOUT, sustain=SustainSpec("sustain_a", refresh)))
    payload = rig.commands.get("sustain_a")()
    duration = next(value for key, value in payload.items() if key.endswith("_duration"))
    with pytest.raises(ValueError) as exc:
        rig.tick(0)
    assert f"{refresh / fps * 1000:g} ms" in str(exc.value)
    assert f"{duration:g} ms" in str(exc.value)


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_capture_fps_is_explicit_error(fps: float) -> None:
    rig = _rig(fps=fps)
    with pytest.raises(ValueError, match="capture fps"):
        rig.tick(0, timestamp=0)


def test_missing_capture_fps_is_explicit_error() -> None:
    rig = _rig()
    rig.services.clear()
    with pytest.raises(ValueError, match="fps"):
        rig.processor.process(StampedFrame(0, 0, None), rig.services)


@pytest.mark.parametrize("payload", [{}, {"button_duration": 0}, {"button_duration": True}, {"button_duration": 1.5}])
def test_sustain_requires_positive_integer_duration(payload: dict) -> None:
    rig = _rig()
    rig.commands.register("sustain_a", lambda: payload)
    with pytest.raises(ValueError, match="sustain_a.*positive integer press duration"):
        rig.tick(0)


def test_scripted_300_ticks_one_action_per_tick_and_none_after_terminal() -> None:
    rig = _rig(config=replace(CONFIG, max_engagements=2), opener=True)
    emissions: list[Action] = []
    terminal_seen = False
    for frame_id in range(300):
        enemy = 100 <= frame_id < 140 or 180 <= frame_id < 220
        if frame_id in (115, 116, 194, 195):
            enemy = False
        action = rig.tick(frame_id, enemy=enemy, low=frame_id % 23 == 0)
        assert action is None or isinstance(action, Action)
        if terminal_seen:
            assert action is None
        if action is not None:
            assert action.frame_id == frame_id
            assert action.timestamp == frame_id / 60
            assert action.payload in [rig.commands.get(name)() for name in BUTTONS]
            emissions.append(action)
        terminal_seen = rig.processor.is_terminal
    assert len({action.frame_id for action in emissions}) == len(emissions)
    assert rig.processor.status == "max_engagements"
    assert rig.processor.counters.engagements == 2
    assert rig.processor.counters.engage_casts == 2
    assert rig.processor.counters.openers_sent == 1
    assert rig.processor.counters.ticks == 300
    assert len(rig.diffs) == 300
    assert rig.diffs[0][0] is None
    assert rig.diffs[1][0] == rig.diffs[0][1]


def test_counters_are_frozen_independent_snapshots() -> None:
    rig = _rig()
    snapshot = rig.processor.counters
    assert snapshot.ticks == 0
    rig.tick(0)
    assert snapshot.ticks == 0
    assert rig.processor.counters.ticks == 1
    with pytest.raises(FrozenInstanceError):
        snapshot.engagements = 1
    assert not hasattr(snapshot, "__dict__")

def test_latest_state_before_first_tick_and_after_each_update() -> None:
    rig = _rig()
    assert rig.processor.latest_state is None
    rig.tick(0)
    assert rig.processor.latest_state is rig.diffs[-1][1]
    rig.tick(1, enemy=True, low=True)
    latest = rig.processor.latest_state
    assert latest is rig.diffs[-1][1]
    assert latest.frame_id == 1
    assert latest.enemy_present and latest.health_low


@pytest.mark.parametrize("latency", [-1, True, 1.5])
def test_constructor_rejects_invalid_latency(latency: int) -> None:
    with pytest.raises(ValueError, match="latency_frames"):
        _rig(latency=latency)


@pytest.mark.parametrize("cooldown", [-1, float("inf"), float("-inf"), float("nan"), True, "1"])
def test_constructor_rejects_invalid_cooldown(cooldown: float) -> None:
    with pytest.raises(ValueError, match="potion_cooldown_seconds"):
        _rig(cooldown=cooldown)


@pytest.mark.parametrize("field", ["opener", "engage", "sustain", "potion"])
def test_constructor_rejects_unknown_command_in_every_surface(field: str) -> None:
    if field == "sustain":
        loadout = replace(LOADOUT, sustain=SustainSpec("missing", 15))
    elif field == "potion":
        loadout = replace(LOADOUT, potion=PotionSpec("missing"))
    elif field == "opener":
        loadout = replace(LOADOUT, opener=("missing",))
    else:
        loadout = replace(LOADOUT, engage=("missing",))
    with pytest.raises(ValueError, match="missing"):
        _rig(loadout=loadout)


def test_zero_cooldown_allows_potions_on_successive_ticks() -> None:
    rig = _rig(cooldown=0)
    rig.expect(rig.tick(0, low=True), "press_lb")
    rig.expect(rig.tick(1, low=True), "press_lb")
    assert rig.processor.counters.potions_used == 2


def test_empty_engage_starts_sustain_immediately() -> None:
    rig = _rig(loadout=replace(LOADOUT, engage=()))
    assert rig.tick(0) is None
    rig.expect(rig.tick(1, enemy=True), _sustain(rig).command)
    assert rig.processor.counters.engage_casts == 0


def test_verified_kill_discards_unemitted_engage_commands() -> None:
    rig = _rig(
        loadout=replace(LOADOUT, engage=("press_left_trigger", "press_x")),
        config=replace(CONFIG, kill_verify_extra_ticks=0), latency=0,
    )
    rig.tick(0)
    rig.expect(rig.tick(1, enemy=True), "press_left_trigger")
    assert rig.tick(2) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.tick(3) is None
    assert rig.processor.counters.engage_casts == 1
    assert rig.processor.counters.sustains_sent == 0


@pytest.mark.parametrize("mode", ["MENU_OTHER", "MAP", "UNKNOWN"])
def test_standalone_survival_left_world_terminates_before_combat_advance(mode: str) -> None:
    rig = _rig(config=replace(CONFIG, idle_clear_seconds=3.0))
    rig.processor = CombatProcessor(
        rig.updater, diff, rig.commands, rig.loadout, rig.config, 0, COOLDOWN, False,
        left_world_seconds=3.0,
    )
    assert rig.tick(0, timestamp=0, mode=mode) is None
    assert rig.tick(1, timestamp=3.0 - 1 / 60, mode=mode) is None
    assert rig.processor.status == "running"
    assert rig.tick(2, timestamp=3.0, mode=mode, low=True, enemy=True) is None
    assert rig.processor.status == "left_world"
    assert rig.processor.combat_state == CombatState.TERMINAL
    assert rig.processor.counters.potions_used == 0
    assert rig.processor.counters.engage_casts == 0


def test_standalone_survival_left_world_disabled_by_default() -> None:
    rig = _rig(config=replace(CONFIG, idle_clear_seconds=1000.0))
    for frame_id, mode in enumerate(("MENU_OTHER", "MAP", "UNKNOWN")):
        assert rig.tick(frame_id, timestamp=frame_id * 100, mode=mode) is None
    assert rig.processor.status == "running"
    assert rig.tick(3, timestamp=201, mode="DEATH") is None
    assert rig.processor.status == "character_dead"


def test_external_survival_ignores_low_health_death_and_left_world() -> None:
    rig = _rig(config=replace(CONFIG, engagement_timeout_seconds=1000.0))
    rig.processor = CombatProcessor(
        rig.updater, diff, rig.commands, rig.loadout, rig.config, 0, COOLDOWN, False,
        standalone_survival=False, left_world_seconds=1.0,
    )
    assert rig.tick(0, low=True, enemy=True, mode="DEATH") is None
    assert rig.processor.combat_state == CombatState.START
    assert rig.processor.status == "running"
    rig.expect(rig.tick(1, low=True, enemy=True), LOADOUT.engage[0])
    rig.expect(rig.tick(2, low=True, enemy=True), _sustain(rig).command)
    for frame_id, mode in enumerate(("MAP", "UNKNOWN", "MENU_OTHER", "DEATH"), start=3):
        before = rig.processor.combat_state
        assert rig.tick(frame_id, timestamp=frame_id * 10, low=True, enemy=True, mode=mode) is None
        assert rig.processor.combat_state == before
        assert rig.processor.status == "running"
    assert rig.processor.counters.potions_used == 0


def test_standalone_survival_potion_preempts_pending_cast_at_same_priority() -> None:
    rig = _rig()
    assert LOADOUT.potion is not None
    rig.expect(rig.tick(0, enemy=True, low=True), LOADOUT.potion.command)
    assert rig.processor.counters.engage_casts == 0
    assert rig.processor.counters.potions_used == 1
    rig.expect(rig.tick(1, enemy=True, low=True), LOADOUT.engage[0])


@pytest.mark.parametrize("already_verifying", [False, True], ids=["attacking", "kill-verify"])
def test_death_sequence_unknown_frames_emit_nothing_and_do_not_count_engagement(
    already_verifying: bool,
) -> None:
    rig = _rig(config=replace(CONFIG, max_engagements=1))
    _begin(rig)
    first_unknown = 3
    if already_verifying:
        rig.tick(3)
        assert rig.processor.combat_state == CombatState.KILL_VERIFY
        first_unknown = 4
    before = rig.processor.combat_state
    end = first_unknown + rig.processor._latency_frames + rig.config.kill_verify_extra_ticks + 2
    for frame_id in range(first_unknown, end):
        assert rig.tick(frame_id, mode="UNKNOWN", low=True) is None
        assert rig.processor.combat_state == before
        assert rig.processor.counters.engagements == 0
        assert rig.processor.status == "running"
    assert rig.tick(end, mode="DEATH", low=True) is None
    assert rig.processor.terminal_reason == "character_dead"
    assert rig.processor.counters.engagements == 0


def test_opener_waits_until_first_in_world_frame() -> None:
    rig = _rig(opener=True)
    for frame_id in range(3):
        assert rig.tick(frame_id, mode="UNKNOWN", enemy=True, low=True) is None
        assert rig.processor.combat_state == CombatState.START
        assert rig.processor.counters.openers_sent == 0
        assert rig.processor.counters.potions_used == 0
    rig.expect(rig.tick(3, enemy=True, low=True), LOADOUT.opener[0], 3)
    assert rig.processor.counters.openers_sent == 1


def test_sustain_stops_outside_world_and_resumes_in_world() -> None:
    rig = _rig()
    _begin(rig)
    for frame_id in range(3, 3 + _sustain(rig).refresh_ticks * 2):
        assert rig.tick(frame_id, mode="MENU_OTHER", enemy=True, low=True) is None
        assert rig.processor.combat_state == CombatState.ATTACKING
        assert rig.processor.counters.sustains_sent == 1
        assert rig.processor.counters.potions_used == 0
    resumed_frame = 3 + _sustain(rig).refresh_ticks * 2
    rig.expect(rig.tick(resumed_frame, enemy=True), _sustain(rig).command, resumed_frame)
    assert rig.processor.counters.sustains_sent == 2


@pytest.mark.parametrize("mode", ["UNKNOWN", "MENU_OTHER", "MAP", "DEATH"])
def test_non_world_gate_blocks_opener_and_kill_verification_with_external_survival(mode: str) -> None:
    rig = _rig()
    rig.processor = CombatProcessor(
        rig.updater, diff, rig.commands, rig.loadout, rig.config, 0, COOLDOWN, True,
        standalone_survival=False,
    )
    assert rig.tick(0, mode=mode, enemy=True, low=True) is None
    assert rig.processor.combat_state == CombatState.START
    rig.expect(rig.tick(1), LOADOUT.opener[0])
    rig.expect(rig.tick(2, timestamp=10, enemy=True), LOADOUT.engage[0])
    rig.expect(rig.tick(3, timestamp=10.1, enemy=True), _sustain(rig).command)
    rig.tick(4, timestamp=10.2)
    assert rig.processor.combat_state == CombatState.KILL_VERIFY
    before = rig.processor.counters
    for frame_id in range(5, 5 + rig.config.kill_verify_extra_ticks + 2):
        assert rig.tick(frame_id, timestamp=11, mode=mode, low=True) is None
        assert rig.processor.combat_state == CombatState.KILL_VERIFY
        assert rig.processor.counters.engagements == before.engagements
        assert rig.processor.counters.sustains_sent == before.sustains_sent
        assert rig.processor.status == "running"
    assert rig.processor.counters.potions_used == 0


@pytest.mark.parametrize("attacking", [False, True], ids=["idle-clear", "engagement-timeout"])
def test_non_world_gate_preserves_elapsed_wall_time_for_combat_timers(attacking: bool) -> None:
    rig = _rig()
    if attacking:
        _begin(rig)
        deadline = 1 / rig.services["capture"].fps + rig.config.engagement_timeout_seconds
        expected = "combat_timeout"
    else:
        assert rig.tick(0) is None
        deadline = rig.config.idle_clear_seconds
        expected = "combat_clear"
    before = rig.processor.combat_state
    assert rig.tick(1000, timestamp=deadline, mode="UNKNOWN", enemy=attacking, low=True) is None
    assert rig.processor.combat_state == before
    assert rig.processor.status == "running"
    assert rig.tick(1001, timestamp=deadline + 1 / 60, enemy=attacking) is None
    assert rig.processor.terminal_reason == expected


def test_non_world_gate_blocks_idle_engagement_and_potion() -> None:
    rig = _rig()
    assert rig.tick(0) is None
    assert rig.tick(1, mode="MAP", enemy=True, low=True) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.counters.engage_casts == 0
    assert rig.processor.counters.potions_used == 0
    rig.expect(rig.tick(2, enemy=True), LOADOUT.engage[0])


def _aim_rig(
    *, config: CombatConfig = CONFIG, episodic: bool = False, opener: bool = False,
    loadout: CombatLoadout = LOADOUT,
) -> Rig:
    rig = _rig(config=config, loadout=loadout)
    rig.processor = CombatProcessor(
        None, diff, rig.commands, loadout, config, 0, COOLDOWN, opener,
        standalone_survival=not episodic, episodic=episodic,
    )
    return rig


def _aim_tick(
    rig: Rig, frame_id: int, *, cluster: ClusterBearing | None = None,
    enemy: bool = True, timestamp: float | None = None, mode: str = "IN_WORLD",
) -> Action | None:
    timestamp = frame_id / 60 if timestamp is None else timestamp
    result = MinimapEnemyDotsResult(0, 0, False, {}, nearest_cluster=cluster) if cluster is not None else None
    state = GameState(
        frame_id=frame_id, timestamp=timestamp, character_moving=False,
        character_moving_frame_id=frame_id, enemy_present=enemy,
        enemy_present_frame_id=frame_id, screen_mode=mode, minimap_enemy_dots=result,
    )
    return rig.processor.step(StampedFrame(frame_id, timestamp, None), state, rig.services)


def _bearing(degrees: float) -> ClusterBearing:
    radians = math.radians(degrees)
    return ClusterBearing(20 * math.cos(radians), 20 * math.sin(radians), 20, 1)


def test_paladin_engage_then_rotation_before_sustain_and_potion_preempts() -> None:
    rig = _rig(loadout=PALADIN)
    assert rig.tick(0) is None
    rig.expect(rig.tick(1, enemy=True, low=True), "press_lb")
    rig.expect(rig.tick(2, enemy=True), "press_y")
    rig.expect(rig.tick(3, enemy=True), "press_left_trigger")
    rig.expect(rig.tick(4, enemy=True), "press_a")
    rig.expect(rig.tick(5, enemy=True), "press_rb")
    rig.expect(rig.tick(6, enemy=True), "sustain_x")
    assert rig.processor.counters.rotation_casts == 2


def test_rotation_waits_for_x_release_then_precedes_step() -> None:
    loadout = replace(PALADIN, engage=(), rotation=(RotationStep("press_a", 1),), melee_reach_px=12)
    rig = _aim_rig(loadout=loadout)
    near, far = ClusterBearing(6, -8, 10, 1), ClusterBearing(12, -16, 20, 1)
    rig.expect(_aim_tick(rig, 0, timestamp=0, cluster=near), "press_a")
    assert _aim_tick(rig, 1, timestamp=.01, cluster=near).payload["button_0"] == 1
    assert _aim_tick(rig, 16, timestamp=.9, cluster=near).payload["button_0"] == 1
    assert _aim_tick(rig, 31, timestamp=1.0, cluster=far) is None
    assert _aim_tick(rig, 32, timestamp=1.399, cluster=far) is None
    rig.expect(_aim_tick(rig, 33, timestamp=1.4, cluster=far), "press_a")
    step = _aim_tick(rig, 34, timestamp=1.41, cluster=far)
    assert step is not None and step.payload == {"move_x": 60, "move_y": -80, "move_duration": 400}
    assert rig.processor.counters.rotation_casts == 2 and rig.processor.counters.steps_sent == 1


@pytest.mark.parametrize("fps", [15, 60])
def test_rotation_uses_seconds_not_frame_rate(fps: int) -> None:
    loadout = replace(PALADIN, engage=(), sustain=None, melee_reach_px=None,
                      rotation=(RotationStep("press_a", 5),))
    rig = _rig(loadout=loadout, fps=fps)
    casts = []
    for frame in range(11 * fps + 1):
        action = rig.tick(frame, timestamp=frame / fps, enemy=True)
        if action is not None:
            rig.expect(action, "press_a")
            casts.append(action.timestamp)
    assert casts == pytest.approx([0, 5, 10], abs=1 / fps)


@pytest.mark.parametrize(("health", "status", "expected"), [
    (0.4, "LOW", False), (None, "UNKNOWN", False), (0.6, "UNKNOWN", False),
    (0.6, "OCCLUDED", False), (0.6, "LOW", True), (0.5, "OK", True),
])
def test_rotation_health_gate(health: float | None, status: str, expected: bool) -> None:
    loadout = replace(PALADIN, engage=(), sustain=None, melee_reach_px=None,
                      rotation=(RotationStep("press_rt", 4, .5),))
    rig = _rig(loadout=loadout)
    action = rig.tick(0, enemy=True, health=health, health_status=status)
    if expected:
        rig.expect(action, "press_rt")
    else:
        assert action is None
    assert rig.processor.counters.rotation_casts == int(expected)


def test_rotation_most_overdue_and_one_per_tick() -> None:
    loadout = replace(PALADIN, engage=(), sustain=None, melee_reach_px=None,
                      rotation=(RotationStep("press_a", 5), RotationStep("press_rb", 2)))
    rig = _rig(loadout=loadout)
    assert rig.tick(0) is None
    rig.expect(rig.tick(1, timestamp=1, enemy=True), "press_a")
    rig.expect(rig.tick(2, timestamp=1, enemy=True), "press_rb")
    rig.expect(rig.tick(3, timestamp=7, enemy=True), "press_rb")
    rig.expect(rig.tick(4, timestamp=7, enemy=True), "press_a")
    assert rig.processor.counters.rotation_casts == 4


def test_prompt_skips_a_but_not_other_rotation(caplog) -> None:
    loadout = replace(PALADIN, engage=(), sustain=None, melee_reach_px=None,
                      rotation=(RotationStep("press_a", 5), RotationStep("press_rb", 5)))
    rig = _rig(loadout=loadout, latency=3)
    rig.tick(0)
    state = GameState(1, .1, False, 1, screen_mode="IN_WORLD", enemy_present=True,
                      enemy_present_frame_id=1, interact_prompt=InteractPromptResult(True, .91, 1))
    with caplog.at_level("INFO"):
        action = rig.processor.step(StampedFrame(1, .1, None), state, rig.services)
    rig.expect(action, "press_rb")
    assert "rotation_skipped_interact" in caplog.text and "0.91" in caplog.text


def test_rotation_restarts_on_next_engagement_not_kill_verify_flicker() -> None:
    config = replace(CONFIG, kill_verify_extra_ticks=1)
    loadout = replace(PALADIN, engage=(), sustain=None, melee_reach_px=None,
                      rotation=(RotationStep("press_a", 5),))
    rig = _rig(loadout=loadout, config=config, latency=0)
    rig.expect(rig.tick(0, enemy=True), "press_a")
    assert rig.tick(1) is None
    assert rig.tick(2, enemy=True) is None
    assert rig.tick(3) is None
    assert rig.tick(4) is None
    assert rig.processor.combat_state == CombatState.IDLE
    rig.expect(rig.tick(5, enemy=True), "press_a")


def test_rotation_remembers_x_hold_after_stall_and_reengagement() -> None:
    config = replace(CONFIG, stall_window_seconds=1.0)
    loadout = replace(PALADIN, engage=(), rotation=(RotationStep("press_a", 10),))
    rig = _aim_rig(loadout=loadout, config=config, episodic=True)

    def tick(frame_id: int, timestamp: float) -> Action | None:
        frame = StampedFrame(frame_id, timestamp, None)
        state = GameState(frame_id, timestamp, False, frame_id, enemy_present=True,
                          enemy_present_frame_id=frame_id, screen_mode="IN_WORLD",
                          target_bar_fill_px=100, target_bar_fill_frame_id=frame_id)
        return rig.processor.step(frame, state, rig.services)

    rig.expect(tick(0, 0), "press_a")
    rig.expect(tick(1, .9), "sustain_x")
    assert tick(2, 1) is None
    assert rig.processor.last_episode_result == "stalled" and not rig.processor.episode_active
    assert tick(3, 1.1) is None
    rig.expect(tick(4, 1.4), "press_a")


def test_melee_disabled_far_cluster_preserves_sustain() -> None:
    rig = _aim_rig(loadout=replace(MELEE_ONLY, melee_reach_px=None))
    action = _aim_tick(rig, 0, cluster=ClusterBearing(-12, 16, 20, 1))
    assert action is not None
    assert action.payload == {"button_1": 1, "button_1_duration": 500,
                              "move_x": -60, "move_y": 80, "move_duration": CONFIG.aim_move_duration_ms}
    assert rig.processor.counters.sustains_sent == rig.processor.counters.aims_sent == 1
    assert rig.processor.counters.steps_sent == 0


def test_melee_far_steps_and_preserves_episode_cadence() -> None:
    rig = _aim_rig(loadout=MELEE_ONLY, episodic=True)
    cluster = ClusterBearing(-12, 16, 20, 1)
    action = _aim_tick(rig, 0, cluster=cluster)
    assert action is not None and action.payload == {"move_x": -60, "move_y": 80, "move_duration": 400}
    assert rig.processor.episode_active and rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.steps_sent == 1 and rig.processor.counters.sustains_sent == 0
    for frame in range(1, 15):
        assert _aim_tick(rig, frame, cluster=cluster) is None
    assert _aim_tick(rig, 15, cluster=cluster).payload == action.payload
    assert rig.processor.counters.steps_sent == 2 and rig.processor.counters.aims_sent == 0


def test_melee_within_reach_aims_and_missing_cluster_sustains() -> None:
    rig = _aim_rig(loadout=MELEE_ONLY)
    action = _aim_tick(rig, 0, cluster=ClusterBearing(6, -8, 10, 1))
    assert action is not None and action.payload == {
        "button_1": 1, "button_1_duration": 500, "move_x": 60, "move_y": -80,
        "move_duration": CONFIG.aim_move_duration_ms}
    rig.expect(_aim_tick(rig, 15, cluster=None), "sustain_a")
    assert rig.processor.counters.sustains_sent == 2 and rig.processor.counters.steps_sent == 0


def test_melee_waits_for_a_release_then_reaims_after_step() -> None:
    rig = _aim_rig(loadout=MELEE_ONLY)
    near = ClusterBearing(6, -8, 10, 1)
    far = ClusterBearing(12, -16, 20, 1)
    assert _aim_tick(rig, 0, cluster=near).payload["button_1"] == 1
    assert _aim_tick(rig, 15, cluster=far, timestamp=.25) is None
    assert _aim_tick(rig, 29, cluster=far, timestamp=.499) is None
    assert rig.processor.counters.sustains_sent == 1 and rig.processor.counters.steps_sent == 0
    action = _aim_tick(rig, 30, cluster=far, timestamp=.5)
    assert action is not None and action.payload == {"move_x": 60, "move_y": -80, "move_duration": 400}
    assert rig.processor._last_aim_bearing is None
    assert _aim_tick(rig, 44, cluster=near, timestamp=.733) is None
    action = _aim_tick(rig, 45, cluster=near, timestamp=.75)
    assert action is not None and action.payload["button_1"] == 1 and "move_duration" in action.payload
    assert rig.processor.counters.sustains_sent == 2 and rig.processor.counters.steps_sent == 1


def test_melee_step_command_is_validated() -> None:
    rig = _rig()
    with pytest.raises(ValueError, match="unknown command 'missing'"):
        CombatProcessor(None, diff, rig.commands, PALADIN, CONFIG, 0, COOLDOWN, step_command="missing")
    with pytest.raises(ValueError, match="stick-only"):
        CombatProcessor(None, diff, rig.commands, PALADIN, CONFIG, 0, COOLDOWN, step_command="sustain_a")


def test_melee_steps_in_kill_verify_and_uses_custom_command() -> None:
    rig = _aim_rig(loadout=MELEE_ONLY, config=replace(CONFIG, kill_verify_extra_ticks=30))
    rig.commands.register("custom_step", lambda: {"move_x": 0, "move_y": 0, "move_duration": 123})
    rig.processor = CombatProcessor(None, diff, rig.commands, MELEE_ONLY, rig.config, 0, COOLDOWN,
                                    step_command="custom_step")
    far = ClusterBearing(12, -16, 20, 1)
    assert _aim_tick(rig, 0, cluster=far).payload["move_duration"] == 123
    action = _aim_tick(rig, 15, cluster=far, enemy=False)
    assert rig.processor.combat_state == CombatState.KILL_VERIFY
    assert action is not None and action.payload == {"move_x": 60, "move_y": -80, "move_duration": 123}
    assert rig.processor.counters.steps_sent == 2 and rig.processor.episode_active


@pytest.mark.parametrize("duration", [500, 501])
def test_aim_duration_must_be_shorter_than_sustain_on_first_step(duration: int) -> None:
    rig = _aim_rig(config=replace(CONFIG, aim_move_duration_ms=duration))
    with pytest.raises(ValueError, match="aim_move_duration_ms.*must be shorter than the sustain press duration"):
        _aim_tick(rig, 0)


@pytest.mark.parametrize("episodic", [False, True], ids=["standalone", "episodic"])
def test_first_sustain_combines_button_and_signed_aim_in_one_packet(episodic: bool) -> None:
    config = replace(CONFIG, aim_stick_magnitude=80, aim_move_duration_ms=150)
    rig = _aim_rig(config=config, episodic=episodic)
    cluster = ClusterBearing(-6, 16, math.hypot(-6, 16), 2)
    rig.expect(_aim_tick(rig, 0, cluster=cluster), LOADOUT.engage[0])
    assert rig.processor.counters.aims_sent == 0
    action = _aim_tick(rig, 1, cluster=cluster)
    assert action is not None
    payload = action.payload
    assert LOADOUT.sustain is not None
    plain = rig.commands.get(LOADOUT.sustain.command)()
    assert {key: payload[key] for key in plain} == plain
    assert payload["move_x"] < 0 < payload["move_y"]
    assert math.hypot(payload["move_x"], payload["move_y"]) == pytest.approx(80, abs=1)
    assert payload["move_duration"] == 150
    assert len(payload) == len(plain) + 3
    assert rig.commands.get(LOADOUT.sustain.command)() == plain
    assert rig.processor.counters.aims_sent == rig.processor.counters.sustains_sent == 1


def test_cluster_straight_up_aims_negative_y() -> None:
    rig = _aim_rig()
    _aim_tick(rig, 0)
    action = _aim_tick(rig, 1, cluster=ClusterBearing(0, -20, 20, 1))
    assert action is not None
    assert action.payload["move_x"] == 0
    assert action.payload["move_y"] == -CONFIG.aim_stick_magnitude


@pytest.mark.parametrize("cluster", [None, ClusterBearing(0, 0, 0, 1), ClusterBearing(0, 0, -1, 1)])
def test_missing_or_nonpositive_cluster_distance_sends_plain_sustain(cluster: ClusterBearing | None) -> None:
    rig = _aim_rig()
    _aim_tick(rig, 0)
    rig.expect(_aim_tick(rig, 1, cluster=cluster), _sustain(rig).command)
    assert rig.processor.counters.aims_sent == 0
    assert rig.processor._last_aim_bearing is None


@pytest.mark.parametrize(
    "initial,next_bearing,threshold,aims",
    [(0, 30, 45, 1), (0, 90, 45, 2), (170, -170, 45, 1), (0, 90, 90, 2), (0, 0, 0, 2)],
    ids=["below-threshold", "above-threshold", "wrap-around", "inclusive-threshold", "zero-threshold"],
)
def test_sustain_reaim_uses_wrapped_inclusive_angular_threshold(
    initial: float, next_bearing: float, threshold: float, aims: int,
) -> None:
    rig = _aim_rig(config=replace(CONFIG, aim_threshold_degrees=threshold))
    _aim_tick(rig, 0)
    assert _aim_tick(rig, 1, cluster=_bearing(initial)) is not None
    previous_bearing = rig.processor._last_aim_bearing
    refresh = 1 + _sustain(rig).refresh_ticks
    action = _aim_tick(rig, refresh, cluster=_bearing(next_bearing))
    assert action is not None
    assert ("move_duration" in action.payload) == (aims == 2)
    assert rig.processor.counters.aims_sent == aims
    if aims == 1:
        assert rig.processor._last_aim_bearing == previous_bearing


def test_aiming_does_not_change_refresh_cadence_or_accumulate_small_drift() -> None:
    rig = _aim_rig()
    _aim_tick(rig, 0)
    _aim_tick(rig, 1, cluster=_bearing(0))
    refresh = _sustain(rig).refresh_ticks
    assert _aim_tick(rig, refresh, cluster=_bearing(90)) is None
    rig.expect(_aim_tick(rig, 1 + refresh, cluster=_bearing(30)), _sustain(rig).command)
    action = _aim_tick(rig, 1 + refresh * 2, cluster=_bearing(60))
    assert action is not None and "move_duration" in action.payload
    assert rig.processor.counters.aims_sent == 2
    assert rig.processor.counters.sustains_sent == 3


def test_new_engagement_resets_aim_but_kill_verify_reentry_does_not() -> None:
    rig = _aim_rig(config=replace(CONFIG, max_engagements=None, kill_verify_extra_ticks=2))
    _aim_tick(rig, 0)
    _aim_tick(rig, 1, cluster=_bearing(0))
    original = rig.processor._last_aim_bearing
    _aim_tick(rig, 2, enemy=False)
    assert rig.processor.combat_state == CombatState.KILL_VERIFY
    _aim_tick(rig, 3)
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor._last_aim_bearing == original
    _aim_tick(rig, 4, enemy=False)
    _aim_tick(rig, 6, enemy=False)
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.counters.engagements == 1
    rig.expect(_aim_tick(rig, 7), LOADOUT.engage[0])
    assert rig.processor._last_aim_bearing is None
    action = _aim_tick(rig, 8, cluster=_bearing(0))
    assert action is not None and "move_duration" in action.payload
    assert rig.processor.counters.aims_sent == 2


def test_episodic_requires_external_survival() -> None:
    rig = _rig()
    with pytest.raises(ValueError, match=r"episodic mode requires standalone_survival=False \(the arbiter owns survival\)"):
        CombatProcessor(None, diff, rig.commands, LOADOUT, CONFIG, 0, COOLDOWN, episodic=True)


def test_episodic_idle_never_terminates_and_properties_are_read_only() -> None:
    rig = _aim_rig(episodic=True)
    assert not rig.processor.episode_active
    assert rig.processor.last_episode_result is None
    assert _aim_tick(rig, 0, enemy=False) is None
    assert _aim_tick(rig, 1000, timestamp=CONFIG.idle_clear_seconds * 2, enemy=False) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert not rig.processor.episode_active
    assert rig.processor.status == "running"
    for name in ("episode_active", "last_episode_result"):
        with pytest.raises(AttributeError):
            setattr(rig.processor, name, True)


def test_episodic_clear_counts_engagements_ignores_limit_and_reengages() -> None:
    rig = _aim_rig(episodic=True, config=replace(CONFIG, max_engagements=1, kill_verify_extra_ticks=1))
    for start in (0, 10):
        rig.expect(_aim_tick(rig, start), LOADOUT.engage[0])
        assert rig.processor.episode_active
        _aim_tick(rig, start + 1, cluster=_bearing(0))
        _aim_tick(rig, start + 2, enemy=False)
        assert rig.processor.episode_active
        assert _aim_tick(rig, start + 3, enemy=False) is None
        assert rig.processor.combat_state == CombatState.IDLE
        assert rig.processor.last_episode_result == "cleared"
        assert rig.processor.status == "running"
    assert rig.processor.counters.engagements == 2
    assert rig.processor.counters.aims_sent == 2
    assert rig.processor.counters.combat_timeouts == 0


def test_episodic_timeout_clears_pending_returns_idle_and_can_reengage() -> None:
    loadout = replace(LOADOUT, engage=("press_left_trigger", "press_x"))
    rig = _aim_rig(
        episodic=True, loadout=loadout, config=replace(CONFIG, engagement_timeout_seconds=0.1),
    )
    rig.expect(_aim_tick(rig, 0, timestamp=0), "press_left_trigger")
    assert _aim_tick(rig, 1, timestamp=0.1) is None
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.last_episode_result == "timeout"
    assert rig.processor.counters.combat_timeouts == 1
    assert rig.processor.counters.engagements == 0
    assert rig.processor.counters.engage_casts == 1
    assert not rig.processor._pending
    assert rig.processor._last_sustain_frame_id is None
    assert rig.processor.status == "running"
    rig.expect(_aim_tick(rig, 2, timestamp=0.2), "press_left_trigger")
    assert rig.processor.episode_active


@pytest.mark.parametrize("aimed", [False, True], ids=["plain", "aimed"])
@pytest.mark.parametrize("outcome", ["cleared", "timeout"])
def test_episode_active_covers_remaining_button_hold_until_exact_expiry(aimed: bool, outcome: str) -> None:
    config = replace(
        CONFIG, kill_verify_extra_ticks=1,
        engagement_timeout_seconds=0.125 if outcome == "timeout" else 1.0,
    )
    rig = _aim_rig(episodic=True, config=config)
    _aim_tick(rig, 0, timestamp=10)
    _aim_tick(rig, 1, timestamp=10.0625, cluster=_bearing(0) if aimed else None)
    assert rig.processor.episode_active
    if outcome == "cleared":
        _aim_tick(rig, 2, timestamp=10.125, enemy=False)
        _aim_tick(rig, 3, timestamp=10.1875, enemy=False)
    else:
        _aim_tick(rig, 2, timestamp=10.125)
    assert rig.processor.combat_state == CombatState.IDLE
    assert rig.processor.last_episode_result == outcome
    assert rig.processor.episode_active
    _aim_tick(rig, 100, timestamp=10.5625 - 1 / 60, enemy=False, mode="UNKNOWN")
    assert rig.processor.episode_active
    _aim_tick(rig, 101, timestamp=10.5625, enemy=False, mode="UNKNOWN")
    assert not rig.processor.episode_active
    assert rig.processor.status == "running"


def test_episode_active_tracks_last_not_first_sustain_timestamp() -> None:
    rig = _aim_rig(episodic=True, config=replace(CONFIG, kill_verify_extra_ticks=1))
    _aim_tick(rig, 0, timestamp=0)
    _aim_tick(rig, 1, timestamp=0.125)
    _aim_tick(rig, 16, timestamp=0.375)
    _aim_tick(rig, 17, timestamp=0.4, enemy=False)
    _aim_tick(rig, 18, timestamp=0.425, enemy=False)
    _aim_tick(rig, 19, timestamp=0.75, enemy=False)
    assert rig.processor.episode_active
    _aim_tick(rig, 20, timestamp=0.875, enemy=False)
    assert not rig.processor.episode_active


def test_episodic_opener_runs_once_and_non_world_gate_blocks_actions() -> None:
    rig = _aim_rig(episodic=True, opener=True, config=replace(CONFIG, kill_verify_extra_ticks=1))
    assert _aim_tick(rig, 0, mode="UNKNOWN") is None
    assert not rig.processor.episode_active
    rig.expect(_aim_tick(rig, 1, timestamp=0), LOADOUT.opener[0])
    assert not rig.processor.episode_active
    assert _aim_tick(rig, 2, timestamp=CONFIG.opener_settle_seconds / 2) is None
    rig.expect(_aim_tick(rig, 3, timestamp=CONFIG.opener_settle_seconds), LOADOUT.engage[0])
    assert _aim_tick(rig, 4, mode="DEATH", timestamp=CONFIG.opener_settle_seconds + 0.1) is None
    assert rig.processor.combat_state == CombatState.ATTACKING
    _aim_tick(rig, 5, enemy=False, timestamp=CONFIG.opener_settle_seconds + 0.2)
    _aim_tick(rig, 6, enemy=False, timestamp=CONFIG.opener_settle_seconds + 0.3)
    rig.expect(_aim_tick(rig, 7, timestamp=CONFIG.opener_settle_seconds + 0.4), LOADOUT.engage[0])
    assert rig.processor.counters.openers_sent == 1
    assert rig.processor.status == "running"


@pytest.mark.parametrize("terminal", ["combat_timeout", "combat_clear", "max_engagements"])
def test_standalone_terminal_statuses_and_timeout_counter_remain_unchanged(terminal: str) -> None:
    config = replace(CONFIG, engagement_timeout_seconds=1, idle_clear_seconds=1,
                     max_engagements=1, kill_verify_extra_ticks=1)
    rig = _aim_rig(config=config)
    if terminal == "combat_clear":
        _aim_tick(rig, 0, enemy=False, timestamp=0)
        _aim_tick(rig, 1, enemy=False, timestamp=1)
    elif terminal == "combat_timeout":
        _aim_tick(rig, 0, timestamp=0)
        _aim_tick(rig, 1, timestamp=1)
    else:
        _aim_tick(rig, 0)
        _aim_tick(rig, 1, enemy=False)
        _aim_tick(rig, 2, enemy=False)
    assert rig.processor.terminal_reason == terminal
    assert rig.processor.counters.combat_timeouts == 0
    assert not rig.processor.episode_active
