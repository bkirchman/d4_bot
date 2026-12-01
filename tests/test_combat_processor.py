from __future__ import annotations

from collections import deque
from dataclasses import FrozenInstanceError, dataclass, replace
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
from d4_bot.combat.loadout import CombatLoadout, PotionSpec, SustainSpec, load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.health import load_health_config
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.state import GameState, GameStateUpdater, StateDiff, diff


CONFIG_DIR = REPO_ROOT / "configs"
BUTTONS = load_buttons_config(CONFIG_DIR / "buttons.yaml")
CONFIG = load_combat_config(CONFIG_DIR, "s09")
LOADOUT = load_combat_loadout(CONFIG.loadout_path, set(BUTTONS))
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
        origin: int | None = None,
    ) -> Action | None:
        timestamp = frame_id / self.services["capture"].fps if timestamp is None else timestamp
        self.updater.states.append(GameState(
            frame_id=frame_id, timestamp=timestamp,
            character_moving=False, character_moving_frame_id=frame_id,
            enemy_present=enemy, enemy_present_frame_id=frame_id,
            enemy_nearby=nearby, enemy_nearby_frame_id=frame_id if origin is None else origin,
            health_low=low, screen_mode=mode,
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
