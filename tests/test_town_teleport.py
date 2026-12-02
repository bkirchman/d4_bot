from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from d4_bot.processors.town_teleport import TeleportToTownSkill, TownTeleportState
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import TownConfig, load_town_config
from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame


ROOT = Path(__file__).resolve().parents[1]


class Rig:
    def __init__(self, latency: int = 2) -> None:
        self.commands = CommandRegistry()
        self.commands.register("teleport", lambda: {"hat_x": 0, "hat_y": -1, "hat_duration": 80})
        self.config = TownConfig("teleport", 10, 20, 3, 3, 35)
        self.survival = SurvivalReflex(self.commands, None, 0, 3)
        self.skill = TeleportToTownSkill(self.commands, self.config, self.survival, latency)
        self.actions: list[Action] = []

    def tick(
        self, frame_id: int, timestamp: float, mode: str, *, town: bool = False,
        read_frame: int | None = None, mounted: bool = False,
    ) -> Action | None:
        frame = StampedFrame(frame_id, timestamp, None)
        state = GameState(
            frame_id, timestamp, False, frame_id, screen_mode=mode, mounted=mounted,
            in_town=town, in_town_frame_id=read_frame,
        )
        action = self.skill.step(frame, state, {})
        if action is not None:
            self.actions.append(action)
        return action


def test_happy_path_distinct_reads_latency_and_one_press() -> None:
    rig = Rig()
    assert rig.tick(0, 0, "IN_WORLD").payload == {"hat_x": 0, "hat_y": -1, "hat_duration": 80}
    assert rig.survival.expected_absence_until == 35
    rig.tick(1, 0.1, "UNKNOWN")
    assert rig.skill.state == TownTeleportState.CASTING
    rig.tick(2, 0.2, "UNKNOWN")
    assert rig.skill.state == TownTeleportState.LOADING
    rig.tick(3, 6, "IN_WORLD", town=True, read_frame=2)
    assert rig.skill.state == TownTeleportState.CONFIRMING
    rig.tick(4, 6.1, "IN_WORLD", town=True, read_frame=4)
    rig.tick(5, 6.2, "IN_WORLD", town=True, read_frame=4)
    rig.tick(6, 6.3, "IN_WORLD", town=True, read_frame=6)
    assert rig.skill.outcome is None
    rig.tick(8, 6.4, "IN_WORLD", town=True, read_frame=8)
    assert rig.skill.outcome == "in_town"
    assert rig.survival.expected_absence_until is None
    assert len(rig.actions) == 1
    assert rig.tick(9, 6.5, "IN_WORLD") is None
    assert len(rig.actions) == 1


def test_cast_interrupted_times_out_and_clears_window() -> None:
    rig = Rig()
    rig.tick(0, 0, "IN_WORLD")
    rig.tick(10, 10, "IN_WORLD")
    assert rig.skill.outcome == "teleport_not_started"
    assert rig.survival.expected_absence_until is None and len(rig.actions) == 1


def test_wait_for_world_times_out_without_press() -> None:
    rig = Rig()
    rig.tick(0, 0, "UNKNOWN")
    rig.tick(10, 10, "UNKNOWN")
    assert rig.skill.outcome == "teleport_not_started" and not rig.actions


def test_loading_timeout_leaves_window_armed() -> None:
    rig = Rig()
    rig.tick(0, 0, "IN_WORLD")
    rig.tick(2, 1, "UNKNOWN")
    rig.tick(3, 21, "UNKNOWN")
    assert rig.skill.outcome == "arrival_timeout"
    assert rig.survival.expected_absence_until == 35


def test_colored_arrival_times_out_and_clears_window() -> None:
    rig = Rig()
    rig.tick(0, 0, "IN_WORLD")
    rig.tick(2, 1, "UNKNOWN")
    rig.tick(4, 7, "IN_WORLD", read_frame=4)
    rig.tick(6, 8, "IN_WORLD", read_frame=6)
    rig.tick(8, 10, "IN_WORLD", read_frame=8)
    assert rig.skill.outcome == "not_in_town"
    assert rig.survival.expected_absence_until is None


def test_six_second_loading_window_and_death() -> None:
    rig = Rig()
    rig.tick(0, 0, "IN_WORLD")
    for frame_id, timestamp in enumerate((0.5, 1, 3, 6), start=1):
        frame = StampedFrame(frame_id, timestamp, None)
        state = GameState(frame_id, timestamp, False, frame_id, screen_mode="UNKNOWN")
        assert rig.survival.check_terminal(frame, state) is None
        rig.skill.step(frame, state, {})
    assert rig.survival.not_in_world_since is None
    death = GameState(5, 6.1, False, 5, screen_mode="DEATH")
    assert rig.survival.check_terminal(StampedFrame(5, 6.1, None), death) == "character_dead"


def test_colored_and_mounted_readings_reset_confirmation() -> None:
    rig = Rig()
    rig.tick(0, 0, "IN_WORLD")
    rig.tick(2, 1, "UNKNOWN")
    rig.tick(4, 2, "IN_WORLD", town=True, read_frame=4)
    rig.tick(6, 2.1, "IN_WORLD", read_frame=6)
    rig.tick(8, 2.2, "IN_WORLD", town=True, read_frame=8)
    rig.tick(9, 2.3, "IN_WORLD", mounted=True, read_frame=8)
    rig.tick(10, 2.4, "IN_WORLD", town=True, read_frame=10)
    rig.tick(12, 2.5, "IN_WORLD", town=True, read_frame=12)
    assert rig.skill.outcome is None
    rig.tick(14, 2.6, "IN_WORLD", town=True, read_frame=14)
    assert rig.skill.outcome == "in_town"


def test_observations_after_deadlines_do_not_succeed() -> None:
    start = Rig()
    start.tick(0, 0, "UNKNOWN")
    start.tick(1, 10.1, "IN_WORLD")
    assert start.skill.outcome == "teleport_not_started" and not start.actions
    casting = Rig()
    casting.tick(0, 0, "IN_WORLD")
    casting.tick(2, 10.1, "UNKNOWN")
    assert casting.skill.outcome == "teleport_not_started"
    loading = Rig()
    loading.tick(0, 0, "IN_WORLD")
    loading.tick(2, 1, "UNKNOWN")
    loading.tick(4, 21.1, "IN_WORLD", town=True, read_frame=4)
    assert loading.skill.outcome == "arrival_timeout"
    confirming = Rig()
    confirming.tick(0, 0, "IN_WORLD")
    confirming.tick(2, 1, "UNKNOWN")
    confirming.tick(4, 2, "IN_WORLD", town=True, read_frame=4)
    confirming.tick(6, 2.1, "IN_WORLD", town=True, read_frame=6)
    confirming.tick(8, 5.1, "IN_WORLD", town=True, read_frame=8)
    assert confirming.skill.outcome == "not_in_town"


def test_town_config_layered_override_and_command_validation(tmp_path: Path) -> None:
    (tmp_path / "town.yaml").write_text((ROOT / "configs" / "town.yaml").read_text(), encoding="utf-8")
    season = tmp_path / "seasons" / "s09"
    season.mkdir(parents=True)
    (season / "overrides.yaml").write_text(yaml.safe_dump({"town": {"town_confirm_reads": 4}}), encoding="utf-8")
    config = load_town_config(tmp_path, "s09")
    assert config.town_confirm_reads == 4
    with pytest.raises(ValueError, match="unknown command"):
        config.validate_commands(CommandRegistry())


@pytest.mark.parametrize("field,value", [
    ("teleport_command", ""), ("leave_timeout_seconds", 0), ("arrive_timeout_seconds", float("nan")),
    ("confirm_timeout_seconds", True), ("session_max_seconds", float("inf")), ("session_max_seconds", 32),
    ("town_confirm_reads", 0), ("town_confirm_reads", True),
])
def test_town_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        replace(TownConfig("teleport", 10, 20, 3, 3, 35), **{field: value})


@pytest.mark.parametrize("latency", [-1, True, 1.5])
def test_invalid_latency_rejected(latency: int) -> None:
    rig = Rig()
    with pytest.raises(ValueError, match="latency_frames"):
        TeleportToTownSkill(rig.commands, rig.config, rig.survival, latency)
