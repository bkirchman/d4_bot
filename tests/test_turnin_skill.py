from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors.interact_label import InteractLabelResult
from d4_bot.detectors.reward_dialog import RewardDialogResult
from d4_bot.processors.turnin import TurnInSkill, TurnInState
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import TownConfig
from d4_bot.turnin_config import load_turnin_config
from framework.interfaces import Action, StampedFrame
from turnin_test_helpers import TEST_CREEP_CONFIG, TEST_WALK_SEGMENTS, use_test_walk_segments


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


class Rig:
    def __init__(self, *, verify: bool = False, latency: int = 2) -> None:
        self.commands = build_command_registry(load_buttons_config(CONFIG / "buttons.yaml"))
        config = load_turnin_config(CONFIG, "s09")
        config = replace(config, walk=replace(config.walk, mode="timed", segments=TEST_WALK_SEGMENTS,
                                              creep=replace(config.walk.creep, enabled=False)))
        config = replace(config, mount=replace(config.mount, enabled=False))
        if verify:
            from d4_bot.map_config import load_map_config
            config = replace(config, favors_check=True, map_config=load_map_config(CONFIG, "s09"))
        self.config = config
        self.survival = SurvivalReflex(self.commands, None, 0, 3)
        self.skill = TurnInSkill(self.commands, config, TownConfig("teleport_favorite", 10, 20, 1, 3, 35),
                                 self.survival, latency)
        self.actions: list[Action] = []

    def tick(
        self, number: int, timestamp: float, *, mode: str = "IN_WORLD", town: bool = True,
        label: bool | None = None, label_id: int | None = None, rows: tuple[str, ...] | None = None,
        highlight: int | None = None, dialog: bool | None = None, dialog_id: int | None = None,
        favors: int | None = None,
    ) -> Action | None:
        label_id = number if label_id is None else label_id
        dialog_id = number if dialog_id is None else dialog_id
        label_result = InteractLabelResult(label, 1 if label else None, 1 if label else None, 0.9, label_id) if label is not None else None
        reward = RewardDialogResult(dialog, rows or ("junk", "junk", "starred", "junk") if dialog else (),
                                    highlight, dialog_id) if dialog is not None else None
        frame = StampedFrame(number, timestamp, None)
        state = GameState(number, timestamp, False, number, screen_mode=mode, in_town=town,
                          in_town_frame_id=number, interact_label=label_result,
                          interact_label_frame_id=label_id if label is not None else None,
                          reward_dialog=reward, reward_dialog_frame_id=dialog_id if dialog is not None else None,
                          grim_favors=favors, grim_favors_frame_id=number if favors is not None else None)
        action = self.skill.step(frame, state, {})
        if action is not None:
            self.actions.append(action)
        return action

    def arrived(self) -> None:
        self.tick(0, 0)
        self.tick(2, 0.1, mode="UNKNOWN")
        self.tick(4, 0.2)
        assert self.skill.state == TurnInState.WALK

    def interact(self) -> None:
        self.arrived()
        self.tick(5, 3.2)
        self.tick(7, 3.3, label=True)
        self.tick(8, 3.4, label=True)
        assert self.skill.state == TurnInState.INTERACT
        assert self.tick(9, 3.5, label=True) is not None

    def reward(self, rows: tuple[str, ...] = ("junk", "junk", "starred", "junk"), highlight: int = 0) -> None:
        self.interact()
        self.tick(11, 3.7, dialog=True, rows=rows, highlight=highlight)
        assert self.skill.state == TurnInState.REWARD


def test_happy_path_exact_actions_and_freshness() -> None:
    rig = Rig()
    rig.reward()
    rig.tick(12, 3.8, dialog=True, highlight=0)
    assert rig.tick(13, 3.9, dialog=True, highlight=1, dialog_id=12) is None
    rig.tick(14, 4.0, dialog=True, highlight=1)
    rig.tick(16, 4.2, dialog=True, highlight=2)
    assert rig.tick(18, 4.4, dialog=True, highlight=2) is None
    assert rig.tick(19, 4.5, dialog=False) is None
    assert rig.skill.outcome == "turnin_done" and rig.skill.reason == "reward"
    assert [a.payload for a in rig.actions] == [
        {"hat_x": 0, "hat_y": -1, "hat_duration": 80},
        {"move_x": -87, "move_y": 50, "move_duration": 200},
        {"move_x": 0, "move_y": 0, "move_duration": 400},
        {"button_1": 1, "button_1_duration": 80},
        {"hat_x": 0, "hat_y": -1, "hat_duration": 80},
        {"hat_x": 0, "hat_y": -1, "hat_duration": 80},
        {"button_1": 1, "button_1_duration": 80},
    ]


def test_missing_crow_stops_turnin_with_neutral() -> None:
    rig = Rig()
    rig.skill._config = replace(rig.config, walk=replace(rig.config.walk, mode="crow", icon_lost_seconds=1))
    resets = []
    rig.skill._reset_crow = lambda: resets.append(True)
    rig.arrived()
    assert resets == [True]
    assert rig.tick(5, 3.2) is None
    action = rig.tick(70, 4.2)
    assert action is not None and action.payload["move_x"] == action.payload["move_y"] == 0
    assert rig.tick(71, 4.3) is None
    assert rig.skill.outcome == "crow_icon_missing"


def test_three_row_reward_selects_third_with_latency() -> None:
    rig = Rig(latency=2)
    rows = ("junk", "junk", "starred")
    rig.reward(rows=rows)
    first = rig.tick(12, 3.8, dialog=True, rows=rows, highlight=0)
    assert first is not None and first.payload["hat_y"] == -1
    assert rig.tick(13, 3.9, dialog=True, rows=rows, highlight=1) is None
    second = rig.tick(14, 4.0, dialog=True, rows=rows, highlight=1)
    assert second is not None and second.payload["hat_y"] == -1
    accept = rig.tick(16, 4.2, dialog=True, rows=rows, highlight=2)
    assert accept is not None and accept.payload["button_1"] == 1


def test_full_walk_segments_before_label() -> None:
    rig = Rig()
    rig.arrived()
    rig.tick(5, 3.21)
    rig.tick(7, 4.42)
    rig.tick(9, 5.63)
    rig.tick(11, 5.8, label=True)
    rig.tick(12, 5.9, label=True)
    rig.tick(13, 6.0, label=True)
    rig.tick(15, 6.2, dialog=True, highlight=2)
    rig.tick(16, 6.3, dialog=True, highlight=2)
    rig.tick(18, 6.5, dialog=False)
    assert rig.skill.outcome == "turnin_done"
    assert [a.payload for a in rig.actions] == [
        {"hat_x": 0, "hat_y": -1, "hat_duration": 80},
        {"move_x": -87, "move_y": 50, "move_duration": 200},
        {"move_x": -100, "move_y": 0, "move_duration": 200},
        {"move_x": -91, "move_y": -42, "move_duration": 200},
        {"move_x": 0, "move_y": 0, "move_duration": 400},
        {"button_1": 1, "button_1_duration": 80},
        {"button_1": 1, "button_1_duration": 80},
    ]


@pytest.mark.parametrize("fps", [30, 60])
def test_fps_independent_action_sequence(fps: int) -> None:
    rig = Rig()
    rig.tick(0, 0)
    rig.tick(2, 2 / fps, mode="UNKNOWN")
    rig.tick(4, 4 / fps)
    next_frame = 5
    while rig.skill.outcome is None and next_frame < fps * 20:
        timestamp = next_frame / fps
        walk = rig.skill._walk
        label = walk.segment_index >= 2
        highlight = 2 if rig.skill.state == TurnInState.REWARD else None
        dialog = True if rig.skill.state in (TurnInState.INTERACT, TurnInState.REWARD) else None
        if rig.skill._accept_sent:
            dialog = False
        rig.tick(next_frame, timestamp, label=label, dialog=dialog, highlight=highlight)
        next_frame += 1
    assert rig.skill.outcome == "turnin_done"
    assert [a.payload for a in rig.actions] == [
        {"hat_x": 0, "hat_y": -1, "hat_duration": 80},
    ] + [{"move_x": -87, "move_y": 50, "move_duration": 200}] * 12 + [
        {"move_x": -100, "move_y": 0, "move_duration": 200},
    ] * 12 + [
        {"move_x": -91, "move_y": -42, "move_duration": 200},
        {"move_x": 0, "move_y": 0, "move_duration": 400},
        {"button_1": 1, "button_1_duration": 80},
        {"button_1": 1, "button_1_duration": 80},
    ]


def test_teleport_failure() -> None:
    rig = Rig()
    rig.tick(0, 0)
    rig.tick(2, 10.1)
    assert rig.skill.outcome == "teleport_failed"


def test_walk_not_found() -> None:
    rig = Rig()
    rig.arrived()
    for frame, timestamp in enumerate((3.21, 4.42, 5.63, 6.74, 8.75), 5):
        rig.tick(frame, timestamp)
    assert rig.skill.outcome == "prompt_not_found"


def test_label_gone_after_neutral() -> None:
    rig = Rig()
    rig.arrived()
    rig.tick(5, 3.2)
    rig.tick(7, 3.3, label=True)
    rig.tick(8, 3.4)
    rig.tick(10, 7.4, label=False)
    assert rig.skill.outcome == "prompt_not_found"


def test_dialog_never_opens() -> None:
    rig = Rig()
    rig.interact()
    rig.tick(11, 7.6, dialog=False)
    assert rig.skill.outcome == "reward_dialog_missing"


def test_disappears_after_menu_press() -> None:
    rig = Rig()
    rig.reward()
    rig.tick(12, 3.8, dialog=True, highlight=0)
    rig.tick(14, 4.0, dialog=False)
    assert rig.skill.outcome == "reward_not_accepted"


def test_dialog_remains_after_accept_without_double_a() -> None:
    rig = Rig()
    rig.reward(highlight=2)
    rig.tick(12, 3.8, dialog=True, highlight=2)
    rig.tick(14, 4, dialog=True, highlight=2)
    rig.tick(15, 6.9, dialog=True, highlight=2)
    assert rig.skill.outcome == "reward_not_accepted"
    assert sum("button_1" in a.payload for a in rig.actions) == 2


def test_stale_disappearance_after_accept_does_not_finish() -> None:
    rig = Rig()
    rig.reward(highlight=2)
    rig.tick(12, 3.8, dialog=True, highlight=2)
    rig.tick(14, 4.0, dialog=False, dialog_id=13)
    assert rig.skill.outcome is None
    rig.tick(15, 4.1, dialog=False)
    assert rig.skill.outcome == "turnin_done"


def test_reward_dialog_expected_absence_window() -> None:
    rig = Rig()
    rig.interact()
    frame = StampedFrame(20, 7.0, None)
    state = GameState(20, 7.0, False, 20, screen_mode="UNKNOWN")
    assert rig.survival.check_terminal(frame, state) is None
    assert rig.survival.expected_absence_until == 19.5


def test_reward_total_timeout_and_session_timeout() -> None:
    rig = Rig()
    rig.reward()
    rig.tick(20, 15.8, dialog=True, highlight=0)
    assert rig.skill.outcome == "reward_not_accepted"
    other = Rig()
    other.tick(0, 0)
    other.tick(1, 90)
    assert other.skill.outcome == "timeout"


def test_session_timeout_neutralizes_active_walk() -> None:
    rig = Rig()
    rig.arrived()
    rig.tick(5, 3.2)
    action = rig.tick(6, 90)
    assert rig.skill.outcome == "timeout"
    assert action is not None and action.payload == {"move_x": 0, "move_y": 0, "move_duration": 400}


def test_reward_actions_use_injected_command_registry() -> None:
    rig = Rig()
    rig.reward()
    rig.commands.register("menu_down", lambda: {"hat_x": 0, "hat_y": -1, "hat_duration": 123})
    action = rig.tick(12, 3.8, dialog=True, highlight=0)
    assert action is not None and action.payload["hat_duration"] == 123


@pytest.mark.parametrize(("rows", "start", "expected"), [
    (("junk", "starred", "starred", "other"), 0, [("hat_y", -1), ("button_1", 1)]),
    (("junk", "junk", "other", "junk"), 0, [("hat_y", -1), ("hat_y", -1), ("button_1", 1)]),
    (("junk", "junk", "junk", "junk"), 1, [("hat_y", 1), ("button_1", 1)]),
    (("starred", "junk", "junk", "junk"), 0, [("button_1", 1)]),
])
def test_row_choices(rows: tuple[str, ...], start: int, expected: list[tuple[str, int]]) -> None:
    rig = Rig()
    rig.reward(rows, start)
    index = start
    for i, (key, value) in enumerate(expected):
        action = rig.tick(12 + i * 2, 3.8 + i * .2, dialog=True, rows=rows, highlight=index)
        assert action is not None and action.payload[key] == value
        if key == "hat_y":
            index -= value
    rig.tick(12 + len(expected) * 2, 4.8, dialog=False)
    assert rig.skill.outcome == "turnin_done"


def test_neutral_and_open_read_freshness() -> None:
    rig = Rig()
    rig.arrived()
    rig.tick(5, 3.2)
    rig.tick(7, 3.3, label=True)
    rig.tick(8, 3.4, label=True)
    assert rig.tick(9, 3.5, label=True, label_id=8) is None
    assert rig.tick(10, 3.6, label=True) is not None
    rig.tick(11, 3.7, dialog=True, highlight=0, dialog_id=11)
    assert rig.skill.state == TurnInState.INTERACT
    rig.tick(12, 3.8, dialog=True, highlight=0)
    assert rig.skill.state == TurnInState.REWARD


@pytest.mark.parametrize(("value", "expected", "note"), [
    (1, "turnin_done", None), (3, "reward_not_accepted", None), (None, "turnin_done", "verify_unavailable"),
])
def test_favors_verification(value: int | None, expected: str, note: str | None) -> None:
    rig = Rig(verify=True)
    rig.reward(highlight=2)
    rig.tick(12, 3.8, dialog=True, highlight=2)
    rig.tick(14, 4.0, dialog=False)
    assert rig.skill.state == TurnInState.VERIFY
    rig.tick(15, 4.1)
    rig.tick(17, 4.3, mode="MAP", favors=value)
    if value is not None:
        rig.tick(18, 4.4, mode="MAP", favors=value)
        rig.tick(19, 4.5, mode="MAP", favors=value)
        rig.tick(21, 4.7)
    else:
        rig.tick(18, 6.4, mode="MAP")
        rig.tick(20, 6.6)
    assert rig.skill.outcome == expected and rig.skill.verify_note == note


@pytest.mark.parametrize(("section", "key", "value"), [
    ("timeouts", "interact_wait_seconds", 0), ("timeouts", "dialog_open_seconds", float("nan")),
    ("timeouts", "reward_total_seconds", True), ("timeouts", "close_wait_seconds", -1),
    ("timeouts", "session_max_seconds", float("inf")), ("verify", "favors_check", 1),
    ("verify", "favors_max_after", -1), ("verify", "favors_max_after", 11),
])
def test_invalid_config(tmp_path: Path, section: str, key: str, value: object) -> None:
    for name in ("turnin.yaml", "buttons.yaml", "map.yaml"):
        (tmp_path / name).write_bytes((CONFIG / name).read_bytes())
    data = yaml.safe_load((tmp_path / "turnin.yaml").read_text())
    use_test_walk_segments(data)
    data[section][key] = value
    (tmp_path / "turnin.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_turnin_config(tmp_path, "s09")


@pytest.mark.parametrize(("section", "key"), [
    ("timeouts", "interact_wait_seconds"), ("timeouts", "dialog_open_seconds"),
    ("timeouts", "reward_total_seconds"), ("timeouts", "close_wait_seconds"),
    ("timeouts", "session_max_seconds"), ("verify", "favors_check"), ("verify", "favors_max_after"),
])
def test_required_config_keys(tmp_path: Path, section: str, key: str) -> None:
    for name in ("turnin.yaml", "buttons.yaml"):
        (tmp_path / name).write_bytes((CONFIG / name).read_bytes())
    data = yaml.safe_load((tmp_path / "turnin.yaml").read_text())
    use_test_walk_segments(data)
    del data[section][key]
    (tmp_path / "turnin.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=key):
        load_turnin_config(tmp_path, "s09")


@pytest.mark.parametrize("section", ["timeouts", "verify"])
def test_required_config_sections(tmp_path: Path, section: str) -> None:
    for name in ("turnin.yaml", "buttons.yaml"):
        (tmp_path / name).write_bytes((CONFIG / name).read_bytes())
    data = yaml.safe_load((tmp_path / "turnin.yaml").read_text())
    use_test_walk_segments(data)
    del data[section]
    (tmp_path / "turnin.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=section):
        load_turnin_config(tmp_path, "s09")


def test_creep_exhaustion_is_terminal_without_pressing_a() -> None:
    rig = Rig()
    walk_config = rig.config.walk
    rig.skill._config = replace(rig.config, walk=replace(
        walk_config, creep=TEST_CREEP_CONFIG,
    ))
    rig.arrived()
    for frame, timestamp in ((5, 3.21), (7, 4.42), (9, 5.63), (11, 6.74)):
        rig.tick(frame, timestamp)
    assert rig.skill.creep_step_count == 1
    neutral = rig.tick(30, 9.74)
    assert neutral is not None and neutral.payload == {"move_x": 0, "move_y": 0, "move_duration": 400}
    assert rig.skill.outcome is None
    rig.tick(31, 9.75)
    assert rig.skill.outcome == "crow_not_reached" and rig.skill.reason == "walk"
    assert rig.skill.state == TurnInState.TERMINAL
    assert rig.tick(32, 9.8, label=True) is None
    assert all("button_1" not in action.payload for action in rig.actions)


def test_session_timeout_neutralizes_creep() -> None:
    rig = Rig()
    walk_config = rig.config.walk
    rig.skill._config = replace(rig.config, walk=replace(
        walk_config, creep=replace(walk_config.creep, enabled=True),
    ))
    rig.arrived()
    for frame, timestamp in ((5, 3.21), (7, 4.42), (9, 5.63), (11, 6.74)):
        rig.tick(frame, timestamp)
    action = rig.tick(12, 90)
    assert rig.skill.outcome == "timeout"
    assert action is not None and action.payload == {"move_x": 0, "move_y": 0, "move_duration": 400}
