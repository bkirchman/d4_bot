from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.interfaces import StampedFrame
from d4_bot.clear_config import load_clear_config
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, MinimapEnemyDotsResult
from d4_bot.processors.clear import ClearProcessor
from d4_bot.processors.travel import TravelMode
from d4_bot.state import GameState
from test_travel_processor import COMBAT_CONFIG, Rig, TRAVEL


ROOT = Path(__file__).resolve().parents[1]
SERVICES = {"capture": SimpleNamespace(fps=60)}
CONFIG = replace(load_clear_config(ROOT / "configs", "s09"), respawn_wait_seconds=5)


def _rig() -> tuple[ClearProcessor, Rig]:
    rig = Rig(travel=replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0))
    return ClearProcessor(None, rig.travel, CONFIG), rig


def _state(i: int, timestamp: float, *, whisper: bool | None = None, read_id: int | None = None,
           red: bool = False, enemy: bool = False, screen: str = "IN_WORLD") -> GameState:
    dots = None
    if red:
        cluster = ClusterBearing(50, 0, 50, 1)
        dots = MinimapEnemyDotsResult(1, 0, False, {}, by_band={"red": BandSummary(1, 0, cluster)})
    return GameState(i, timestamp, False, i, screen_mode=screen, enemy_present=enemy,
                     enemy_present_frame_id=i if enemy else None, minimap_enemy_dots=dots,
                     whisper_silenced=whisper, whisper_silenced_frame_id=read_id)


def _tick(processor: ClearProcessor, state: GameState):
    return processor.step(StampedFrame(state.frame_id, state.timestamp, None), state, SERVICES)


def test_completion_requires_distinct_consecutive_reads_and_resets() -> None:
    processor, _ = _rig()
    for i, value, read_id in [(0, True, 0), (1, True, 0), (2, None, None), (3, False, 3),
                              (4, True, 4), (5, True, 4), (6, True, 6)]:
        _tick(processor, _state(i, i / 60, whisper=value, read_id=read_id))
        assert not processor.is_terminal
    assert processor.counters.silenced_reads == 2
    assert _tick(processor, _state(7, 0.1, whisper=True, read_id=7)) is None
    assert processor.terminal_status == "whisper_complete"


def test_completion_while_fighting() -> None:
    processor, rig = _rig()
    _tick(processor, _state(0, 0, enemy=True))
    assert rig.travel.mode == TravelMode.FIGHT
    for i in range(1, 4):
        _tick(processor, _state(i, i / 60, enemy=True, whisper=True, read_id=i))
    assert processor.terminal_status == "whisper_complete"


def test_clear_outcome_written_to_log() -> None:
    rig = Rig()
    stream = io.StringIO()
    processor = ClearProcessor(None, rig.travel, CONFIG, log_stream=stream)
    for i in range(3):
        _tick(processor, _state(i, i / 60, whisper=True, read_id=i))
    assert json.loads(stream.getvalue())["outcome"] == "whisper_complete"


def test_no_targets_waits_from_navigate_entry_and_red_read() -> None:
    processor, rig = _rig()
    _tick(processor, _state(0, 10))
    assert rig.travel.mode == TravelMode.NAVIGATE
    _tick(processor, _state(1, 14.9))
    assert not processor.is_terminal
    _tick(processor, _state(2, 15, red=True))
    _tick(processor, _state(3, 19.9))
    assert not processor.is_terminal
    _tick(processor, _state(4, 20))
    assert processor.status == "no_targets"
    assert processor.counters.red_seen_ticks == 1


def test_no_targets_does_not_count_menu_or_fight() -> None:
    processor, rig = _rig()
    rig.survival._left_world_seconds = 100
    _tick(processor, _state(0, 0))
    _tick(processor, _state(1, 1, screen="MAP"))
    _tick(processor, _state(2, 20, screen="MAP"))
    assert not processor.is_terminal
    _tick(processor, _state(3, 21))
    assert not processor.is_terminal
    _tick(processor, _state(4, 22, enemy=True, red=True))
    assert rig.travel.mode == TravelMode.FIGHT
    _tick(processor, _state(5, 50, enemy=True, red=True))
    assert not processor.is_terminal


def test_red_seen_during_fight_and_return_to_navigation_restart_wait() -> None:
    rig = Rig(
        travel=replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0),
        combat_config=replace(COMBAT_CONFIG, engagement_timeout_seconds=1.0),
    )
    processor = ClearProcessor(None, rig.travel, CONFIG)
    _tick(processor, _state(0, 0, enemy=True))
    _tick(processor, _state(1, 0.1, enemy=True))
    assert rig.travel.mode == TravelMode.FIGHT
    _tick(processor, _state(2, 0.9, enemy=True, red=True))
    _tick(processor, _state(3, 1.2, enemy=True))
    assert rig.travel.mode == TravelMode.NAVIGATE
    _tick(processor, _state(4, 6.19))
    assert not processor.is_terminal
    _tick(processor, _state(5, 6.2))
    assert processor.terminal_status == "no_targets"


@pytest.mark.parametrize("reason", ["character_dead", "travel_timeout"])
def test_travel_terminal_passes_through(reason: str) -> None:
    processor, _ = _rig()
    _tick(processor, _state(0, 0))
    if reason == "character_dead":
        _tick(processor, _state(1, 1, screen="DEATH"))
    else:
        _tick(processor, _state(1, 1000))
    assert processor.terminal_status == reason


def test_process_and_step_parity() -> None:
    processor, rig = _rig()
    other, other_rig = _rig()
    processor._updater = rig.updater
    states = [_state(0, 0), _state(1, 1, red=True), _state(2, 2, whisper=True, read_id=2)]
    for state in states:
        rig.updater.states.append(state)
        frame = StampedFrame(state.frame_id, state.timestamp, None)
        left = processor.process(frame, SERVICES)
        right = other.step(frame, state, SERVICES)
        assert (left.payload if left else None) == (right.payload if right else None)
        assert processor.counters == other.counters
        assert rig.travel.mode == other_rig.travel.mode
    assert processor.travel_counters == rig.travel.counters


def test_process_without_updater_raises() -> None:
    processor, _ = _rig()
    with pytest.raises(RuntimeError, match=r"process\(\) requires an updater"):
        processor.process(StampedFrame(0, 0, None), SERVICES)
