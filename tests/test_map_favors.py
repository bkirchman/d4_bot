from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame
from d4_bot.map_config import MapConfig, load_map_config
from d4_bot.processors.map_favors import MapFavorsState, ReadFavorsSkill
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex


ROOT = Path(__file__).resolve().parents[1]


class Rig:
    def __init__(self, *, latency: int = 2, config: MapConfig | None = None) -> None:
        self.commands = CommandRegistry()
        self.commands.register("open", lambda: {"button_8": 1, "button_8_duration": 80})
        self.commands.register("close", lambda: {"button_2": 1, "button_2_duration": 80})
        self.config = config or MapConfig("open", "close", 3, 2, 3, 3, 10)
        self.survival = SurvivalReflex(self.commands, None, 0, 1)
        self.skill = ReadFavorsSkill(self.commands, self.config, self.survival, latency)
        self.actions: list[Action] = []

    def tick(
        self, frame_id: int, timestamp: float, mode: str, favors: int | None = None,
        read_frame_id: int | None = None,
    ) -> Action | None:
        frame = StampedFrame(frame_id, timestamp, None)
        state = GameState(
            frame_id, timestamp, False, frame_id, screen_mode=mode, grim_favors=favors,
            grim_favors_frame_id=read_frame_id if read_frame_id is not None else (frame_id if favors is not None else None),
        )
        action = self.skill.step(frame, state, {})
        if action is not None:
            self.actions.append(action)
        return action


def test_happy_path_latency_reads_and_single_presses() -> None:
    rig = Rig()
    assert rig.tick(0, 0, "IN_WORLD").payload == {"button_8": 1, "button_8_duration": 80}
    assert rig.survival.expected_absence_until == 10
    assert rig.tick(1, 0.1, "MAP", 5) is None
    assert rig.skill.state == MapFavorsState.OPENING
    assert rig.tick(2, 0.2, "MAP", 5) is None
    assert rig.skill.state == MapFavorsState.READ
    assert rig.tick(3, 0.3, "MAP", 5, read_frame_id=2) is None
    assert rig.tick(4, 0.4, "MAP", 5) is None
    assert rig.tick(5, 0.5, "MAP", 5).payload == {"button_2": 1, "button_2_duration": 80}
    assert rig.tick(6, 0.6, "IN_WORLD") is None
    assert rig.skill.outcome is None
    assert rig.tick(7, 0.7, "IN_WORLD") is None
    assert rig.skill.outcome == "favors_read" and rig.skill.favors == 5
    assert rig.survival.expected_absence_until is None
    assert len(rig.actions) == 2
    assert rig.tick(8, 0.8, "IN_WORLD") is None and len(rig.actions) == 2


def test_map_already_open_arms_and_reads_without_open_press() -> None:
    rig = Rig()
    assert rig.tick(0, 0, "MAP", 4) is None
    assert rig.survival.expected_absence_until == 10
    assert rig.tick(1, 0.1, "MAP", 4) is None
    assert rig.tick(2, 0.2, "MAP", 4) is not None
    assert rig.tick(4, 0.4, "IN_WORLD") is None
    assert rig.skill.outcome == "favors_read" and rig.skill.favors == 4
    assert len(rig.actions) == 1 and rig.actions[0].payload["button_2"] == 1


@pytest.mark.parametrize(("favors", "closes"), [(5, False), (10, True)])
def test_keep_open_below_threshold(favors: int, closes: bool) -> None:
    rig = Rig()
    rig.skill = ReadFavorsSkill(rig.commands, rig.config, rig.survival, 2, keep_open_below=10)
    rig.tick(0, 0, "MAP", favors)
    rig.tick(1, 0.1, "MAP", favors)
    action = rig.tick(2, 0.2, "MAP", favors)
    if closes:
        assert action is not None and action.payload["button_2"] == 1
        rig.tick(4, 0.4, "IN_WORLD")
    else:
        assert action is None and not rig.actions
    assert rig.skill.outcome == "favors_read"
    assert rig.skill.favors == favors
    assert rig.survival.expected_absence_until is None


@pytest.mark.parametrize("initial", ["UNKNOWN", "IN_WORLD"])
def test_open_timeout(initial: str) -> None:
    rig = Rig()
    rig.tick(0, 0, initial)
    assert rig.tick(10, 3, "UNKNOWN") is None
    assert rig.skill.outcome == "map_open_timeout"
    assert len(rig.actions) == (1 if initial == "IN_WORLD" else 0)
    assert rig.survival.expected_absence_until == (10 if initial == "IN_WORLD" else None)


def test_unreadable_still_closes() -> None:
    rig = Rig()
    rig.tick(0, 0, "MAP", 3)
    rig.tick(1, 1, "MAP", 4)
    close = rig.tick(2, 2, "MAP", 3)
    assert close is not None and close.payload["button_2"] == 1
    rig.tick(4, 2.2, "IN_WORLD")
    assert rig.skill.outcome == "favors_unreadable" and rig.skill.favors is None
    assert rig.survival.expected_absence_until is None


def test_close_timeout_preserves_window() -> None:
    rig = Rig()
    rig.tick(0, 0, "MAP", 5)
    rig.tick(1, 0.1, "MAP", 5)
    rig.tick(2, 0.2, "MAP", 5)
    rig.tick(3, 3.2, "MAP")
    assert rig.skill.outcome == "map_close_timeout"
    assert rig.skill.favors == 5 and rig.survival.expected_absence_until == 10
    assert len(rig.actions) == 1


def test_read_requires_new_post_open_inferences_and_agreement() -> None:
    rig = Rig()
    rig.tick(0, 0, "IN_WORLD")
    rig.tick(2, 0.2, "MAP", 8, read_frame_id=0)
    rig.tick(3, 0.3, "MAP", 4)
    rig.tick(4, 0.4, "MAP", 5)
    rig.tick(5, 0.5, "MAP", 5)
    assert rig.skill.state == MapFavorsState.READ
    assert rig.tick(6, 0.6, "MAP", 5) is not None
    assert rig.skill.favors == 5


def test_late_open_and_start_observations_do_not_extend_timeout() -> None:
    opening = Rig()
    opening.tick(0, 0, "IN_WORLD")
    assert opening.tick(10, 3.1, "MAP", 5) is None
    assert opening.skill.outcome == "map_open_timeout"
    waiting = Rig()
    waiting.tick(0, 0, "UNKNOWN")
    assert waiting.tick(1, 3.1, "IN_WORLD") is None
    assert waiting.skill.outcome == "map_open_timeout" and not waiting.actions


def test_late_read_and_close_observations_do_not_extend_timeouts() -> None:
    unreadable = Rig()
    unreadable.tick(0, 0, "MAP", 5)
    unreadable.tick(1, 0.1, "MAP", 5)
    assert unreadable.tick(2, 2.1, "MAP", 5) is not None
    assert unreadable.skill.favors is None
    unreadable.tick(4, 2.2, "IN_WORLD")
    assert unreadable.skill.outcome == "favors_unreadable"

    closing = Rig()
    closing.tick(0, 0, "MAP", 5)
    closing.tick(1, 0.1, "MAP", 5)
    closing.tick(2, 0.2, "MAP", 5)
    closing.tick(4, 3.3, "IN_WORLD")
    assert closing.skill.outcome == "map_close_timeout"
    assert closing.survival.expected_absence_until == 10


def test_map_config_layered_override_and_command_validation(tmp_path: Path) -> None:
    (tmp_path / "map.yaml").write_text((ROOT / "configs" / "map.yaml").read_text(), encoding="utf-8")
    season = tmp_path / "seasons" / "s09"
    season.mkdir(parents=True)
    (season / "overrides.yaml").write_text(yaml.safe_dump({"map": {"favors_reads_required": 4}}), encoding="utf-8")
    config = load_map_config(tmp_path, "s09")
    assert config.favors_reads_required == 4
    with pytest.raises(ValueError, match="unknown command"):
        config.validate_commands(CommandRegistry())


@pytest.mark.parametrize("field,value", [
    ("open_command", ""), ("close_command", None), ("open_timeout_seconds", 0),
    ("read_timeout_seconds", float("nan")), ("close_timeout_seconds", True),
    ("session_max_seconds", float("inf")), ("session_max_seconds", 7),
    ("favors_reads_required", 0), ("favors_reads_required", True),
])
def test_map_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        replace(MapConfig("open", "close", 3, 2, 3, 3, 10), **{field: value})


@pytest.mark.parametrize("latency", [-1, True, 1.5])
def test_invalid_latency_rejected(latency: int) -> None:
    rig = Rig()
    with pytest.raises(ValueError, match="latency_frames"):
        ReadFavorsSkill(rig.commands, rig.config, rig.survival, latency)
