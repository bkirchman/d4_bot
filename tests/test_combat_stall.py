from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from framework.interfaces import StampedFrame
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.state import GameState, diff
from d4_bot.combat.config import load_combat_config
from test_travel_processor import COMMANDS, COMBAT_CONFIG, CONFIG_DIR, HEALTH, LOADOUT


CONFIG = replace(COMBAT_CONFIG, stall_window_seconds=2.0, stall_min_change_px=12,
                 engagement_timeout_seconds=1000.0)


class Rig:
    def __init__(self, *, latency: int = 0, episodic: bool = True, fps: int = 60) -> None:
        self.processor = CombatProcessor(
            None, diff, COMMANDS, LOADOUT, CONFIG, latency, HEALTH.potion_cooldown_s, False,
            standalone_survival=not episodic, episodic=episodic,
        )
        self.services = {"capture": SimpleNamespace(fps=fps)}

    def tick(self, frame_id: int, timestamp: float, fill: int | None = None,
             read_id: int | None = None, enemy: bool = True) -> None:
        frame = StampedFrame(frame_id, timestamp, None)
        state = GameState(frame_id, timestamp, False, frame_id, enemy_present=enemy,
                          enemy_present_frame_id=frame_id, screen_mode="IN_WORLD",
                          target_bar_fill_px=fill, target_bar_fill_frame_id=read_id)
        self.processor.step(frame, state, self.services)


def test_constant_fill_stalls_without_timeout() -> None:
    rig = Rig()
    rig.tick(0, 0, 318, 0)
    rig.tick(1, 1.99, 318, 1)
    assert rig.processor.combat_state == CombatState.ATTACKING
    rig.tick(2, 2, 318, 2)
    assert rig.processor.combat_state == CombatState.IDLE
    assert not rig.processor.episode_active
    assert rig.processor.last_episode_result == "stalled"
    assert rig.processor.counters.stalls == 1
    assert rig.processor.counters.combat_timeouts == 0


@pytest.mark.parametrize("new_fill", [306, 330])
def test_large_change_in_either_direction_restarts_window(new_fill: int) -> None:
    rig = Rig()
    rig.tick(0, 0, 318, 0)
    rig.tick(1, 1.9, new_fill, 1)
    rig.tick(2, 2.0, new_fill, 2)
    assert rig.processor.counters.stalls == 0
    rig.tick(3, 3.9, new_fill, 3)
    assert rig.processor.counters.stalls == 1


def test_small_changes_are_measured_against_reference() -> None:
    rig = Rig()
    rig.tick(0, 0, 318, 0)
    rig.tick(1, 1, 307, 1)
    rig.tick(2, 2, 307, 2)
    assert rig.processor.last_episode_result == "stalled"


def test_bar_disappearing_clears_window() -> None:
    rig = Rig()
    rig.tick(0, 0, 318, 0)
    rig.tick(1, 1.9, None, 1)
    rig.tick(2, 3, 318, 2)
    rig.tick(3, 4.9, 318, 3)
    assert rig.processor.counters.stalls == 0
    rig.tick(4, 5, 318, 4)
    assert rig.processor.counters.stalls == 1


def test_stale_and_pre_latency_reads_are_ignored() -> None:
    rig = Rig(latency=2)
    rig.tick(10, 0, 318, 10)
    rig.tick(11, 5, 318, 11)
    rig.tick(12, 6, 318, 12)
    rig.tick(13, 9, 318, 12)
    assert rig.processor.counters.stalls == 0
    rig.tick(14, 9, 318, 14)
    assert rig.processor.counters.stalls == 1


@pytest.mark.parametrize("fps", [60, 90, 120])
def test_window_uses_timestamps_not_fps(fps: int) -> None:
    rig = Rig(fps=fps)
    rig.tick(0, 0, 318, 0)
    rig.tick(1, 1.99, 318, 1)
    assert rig.processor.counters.stalls == 0
    rig.tick(2, 2, 318, 2)
    assert rig.processor.counters.stalls == 1


def test_absent_detector_is_inert() -> None:
    rig = Rig()
    rig.tick(0, 0)
    rig.tick(1, 10)
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.stalls == 0


def test_non_episodic_combat_does_not_stall() -> None:
    rig = Rig(episodic=False)
    rig.tick(0, 0, 318, 0)
    rig.tick(1, 10, 318, 1)
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.stalls == 0
    assert rig.processor.last_episode_result is None


@pytest.mark.parametrize("key", ["stall_window_seconds", "stall_ignore_seconds", "stall_min_change_px"])
@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "1", None])
def test_stall_config_rejects_invalid_values(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        replace(CONFIG, **{key: value})


@pytest.mark.parametrize("key", ["stall_window_seconds", "stall_ignore_seconds", "stall_min_change_px"])
def test_stall_config_keys_required(tmp_path, key: str) -> None:
    values = yaml.safe_load((CONFIG_DIR / "combat.yaml").read_text(encoding="utf-8"))
    del values["combat"][key]
    (tmp_path / "combat.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_combat_config(tmp_path, "s09")
