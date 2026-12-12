from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.processors.turnin import TurnInSkill, TurnInState
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import TownConfig
from d4_bot.turnin_config import load_turnin_config
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import Action, StampedFrame
from test_run_combat import FakeDetector
from test_run_turnin import setup
import run_turnin as runner


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
MOUNT = {"hat_x": 1, "hat_y": 0, "hat_duration": 80}


class MountRig:
    def __init__(self, *, enabled: bool = True, retries: int = 1, latency: int = 2) -> None:
        self.commands = build_command_registry(load_buttons_config(CONFIG / "buttons.yaml"))
        config = load_turnin_config(CONFIG, "s09")
        self.config = replace(config, walk=replace(config.walk, mode="timed"),
                              mount=replace(config.mount, enabled=enabled, retry_presses=retries))
        survival = SurvivalReflex(self.commands, None, 0, 3)
        self.skill = TurnInSkill(
            self.commands, self.config, TownConfig("teleport_favorite", 10, 20, 1, 3, 35), survival, latency,
        )
        self.actions: list[Action] = []

    def tick(
        self, number: int, timestamp: float, *, mounted: bool = False,
        mode: str = "IN_WORLD", read_id: int | None = None,
    ) -> Action | None:
        frame = StampedFrame(number, timestamp, None)
        state = GameState(
            number, timestamp, False, number, screen_mode=mode, screen_mode_frame_id=number if read_id is None else read_id,
            mounted=mounted, in_town=not mounted, in_town_frame_id=number,
        )
        action = self.skill.step(frame, state, {})
        if action is not None:
            self.actions.append(action)
        return action

    def arrive(self) -> Action | None:
        self.tick(0, 0)
        self.tick(2, 0.1, mode="UNKNOWN")
        return self.tick(4, 0.2)


def test_mount_happy_path_waits_for_fresh_latency_read() -> None:
    rig = MountRig()
    assert rig.arrive().payload == MOUNT
    assert rig.skill.state == TurnInState.MOUNT
    assert rig.tick(5, 0.3, mounted=True) is None
    assert rig.tick(6, 0.4, mounted=True, read_id=5) is None
    assert rig.skill.state == TurnInState.MOUNT
    assert rig.tick(7, 0.5, mounted=True, read_id=6) is None
    assert rig.skill.state == TurnInState.WALK
    assert rig.skill._walk.arrival_start_frame_id == 7
    assert rig.skill._walk.arrival_start_timestamp == 0.5
    assert rig.tick(8, 3.49, mounted=True) is None
    assert "move_x" in rig.tick(9, 3.5, mounted=True).payload
    assert [a.payload for a in rig.actions].count(MOUNT) == 1


def test_already_mounted_after_teleport_skips_mount_press() -> None:
    rig = MountRig()

    class Arrived:
        outcome = "in_town"

        def step(self, frame, state, services):
            return None

    rig.skill._teleport = Arrived()
    assert rig.tick(10, 1.0, mounted=True) is None
    assert rig.skill.state == TurnInState.WALK
    assert rig.skill._walk.arrival_start_frame_id == 10
    assert rig.actions == []


def test_never_repress_when_mounted_even_if_read_is_stale() -> None:
    rig = MountRig()
    rig.arrive()
    assert rig.tick(9, 3.2, mounted=True, read_id=4) is None
    assert rig.skill.outcome == "mount_failed"
    assert rig.skill.reason == "mount"
    assert [a.payload for a in rig.actions].count(MOUNT) == 1


def test_mount_confirmation_after_retry_never_presses_again() -> None:
    rig = MountRig()
    rig.arrive()
    assert rig.tick(6, 3.2).payload == MOUNT
    assert rig.tick(7, 3.3, mounted=True) is None
    assert rig.tick(8, 3.4, mounted=True) is None
    assert rig.skill.state == TurnInState.WALK
    rig.tick(9, 6.4, mounted=True)
    assert [a.payload for a in rig.actions].count(MOUNT) == 2


@pytest.mark.parametrize("retries", [0, 1, 2])
def test_mount_retries_then_fails(retries: int) -> None:
    rig = MountRig(retries=retries)
    rig.arrive()
    for i in range(retries):
        assert rig.tick(6 + 2 * i, 3.2 + 3 * i).payload == MOUNT
        assert rig.skill.state == TurnInState.MOUNT
    assert rig.tick(6 + 2 * retries, 3.2 + 3 * retries) is None
    assert rig.skill.outcome == "mount_failed" and rig.skill.reason == "mount"
    assert [a.payload for a in rig.actions].count(MOUNT) == retries + 1


@pytest.mark.parametrize(("mode", "read_id"), [("IN_WORLD", 4), ("UNKNOWN", 8)])
def test_mount_never_retries_without_fresh_in_world_read(mode: str, read_id: int) -> None:
    rig = MountRig()
    rig.arrive()
    assert rig.tick(8, 3.2, mode=mode, read_id=read_id) is None
    assert rig.skill.outcome == "mount_failed"
    assert [a.payload for a in rig.actions].count(MOUNT) == 1


def test_mount_disabled_preserves_on_foot_action_sequence() -> None:
    rig = MountRig(enabled=False)
    assert rig.arrive() is None
    assert rig.skill.state == TurnInState.WALK
    assert rig.skill._walk.arrival_start_frame_id == 4
    assert rig.tick(5, 3.2).payload == {"move_x": -100, "move_y": 0, "move_duration": 200}
    assert [a.payload for a in rig.actions] == [
        {"hat_x": 0, "hat_y": -1, "hat_duration": 80},
        {"move_x": -100, "move_y": 0, "move_duration": 200},
    ]


@pytest.mark.parametrize("fps", [30, 60])
def test_mount_retry_timeout_is_fps_independent(fps: int) -> None:
    rig = MountRig()
    rig.arrive()
    for i in range(1, fps * 6 + 1):
        rig.tick(4 + i, 0.2 + i / fps)
    presses = [a for a in rig.actions if a.payload == MOUNT]
    assert [a.timestamp for a in presses] == pytest.approx([0.2, 3.2])
    assert rig.skill.outcome == "mount_failed"


@pytest.mark.parametrize(("key", "value"), [
    ("enabled", 1), ("enabled", "true"), ("command", ""), ("command", 1),
    ("confirm_seconds", 0), ("confirm_seconds", -1), ("confirm_seconds", True),
    ("confirm_seconds", float("nan")), ("confirm_seconds", float("inf")),
    ("retry_presses", -1), ("retry_presses", 1.5), ("retry_presses", True),
])
def test_invalid_mount_config(tmp_path: Path, key: str, value: object) -> None:
    for name in ("turnin.yaml", "buttons.yaml"):
        (tmp_path / name).write_bytes((CONFIG / name).read_bytes())
    data = yaml.safe_load((tmp_path / "turnin.yaml").read_text())
    data["mount"][key] = value
    (tmp_path / "turnin.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=key):
        load_turnin_config(tmp_path, "s09")


@pytest.mark.parametrize("key", ["enabled", "command", "confirm_seconds", "retry_presses"])
def test_mount_config_requires_keys(tmp_path: Path, key: str) -> None:
    for name in ("turnin.yaml", "buttons.yaml"):
        (tmp_path / name).write_bytes((CONFIG / name).read_bytes())
    data = yaml.safe_load((tmp_path / "turnin.yaml").read_text())
    del data["mount"][key]
    (tmp_path / "turnin.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=key):
        load_turnin_config(tmp_path, "s09")


@pytest.mark.parametrize("section", [None, [], "mount"])
def test_mount_config_requires_mapping(tmp_path: Path, section: object) -> None:
    for name in ("turnin.yaml", "buttons.yaml"):
        (tmp_path / name).write_bytes((CONFIG / name).read_bytes())
    data = yaml.safe_load((tmp_path / "turnin.yaml").read_text())
    data["mount"] = section
    (tmp_path / "turnin.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="mount"):
        load_turnin_config(tmp_path, "s09")


@pytest.mark.parametrize("enabled", [False, True])
def test_mount_config_rejects_unknown_command(enabled: bool) -> None:
    config = load_turnin_config(CONFIG, "s09")
    config = replace(config, mount=replace(config.mount, command="missing", enabled=enabled))
    commands = build_command_registry(load_buttons_config(CONFIG / "buttons.yaml"))
    with pytest.raises(ValueError, match="missing"):
        config.validate_commands(commands)


def test_mount_horse_button_config_loads() -> None:
    buttons = load_buttons_config(CONFIG / "buttons.yaml")
    assert buttons["mount_horse"] == {"type": "hat_duration", "hat_x": 1, "hat_y": 0, "duration_ms": 80}
    assert build_command_registry(buttons).get("mount_horse")() == MOUNT


def test_verbose_mount_and_walk_show_mounted_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory, _, _, _, _, stdout, deps = setup(tmp_path)
    screen = FakeDetector(lambda frame: ScreenModeResult("IN_WORLD", "IN_WORLD", ("horse",)))
    screen.mounted_evidence = ("horse",)
    deps = runner.Dependencies(
        build_capture=deps.build_capture, build_output=deps.build_output, time=deps.time, stdout=stdout,
        build_detectors=lambda *args, **kwargs: {
            "screen_mode": screen, "skill_bar_color": FakeDetector(lambda frame: False),
        },
    )

    class Skill:
        state = TurnInState.TELEPORT
        reason = "mount"
        outcome = None
        verify_note = None

        def __init__(self, *args):
            self.count = 0

        def step(self, frame, state, services):
            self.count += 1
            self.state = (TurnInState.MOUNT if self.count == 1 else
                          TurnInState.WALK if self.count == 2 else TurnInState.TERMINAL)
            if self.count == 3:
                self.outcome = "mount_failed"
            return None

    monkeypatch.setattr(runner, "TurnInSkill", Skill)
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0", "--verbose"], deps=deps) == 5
    assert "state=mount mounted=True" in stdout.getvalue()
    assert "state=walk mounted=True" in stdout.getvalue()


def test_mount_failed_exit_code_and_verbose_mounted_states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path)

    class Skill:
        state = TurnInState.TELEPORT
        reason = "mount"
        outcome = None
        verify_note = None

        def __init__(self, *args):
            self.count = 0

        def step(self, frame, state, services):
            self.count += 1
            self.state = (TurnInState.MOUNT if self.count == 1 else
                          TurnInState.WALK if self.count == 2 else TurnInState.TERMINAL)
            if self.count == 3:
                self.outcome = "mount_failed"
            return None

    monkeypatch.setattr(runner, "TurnInSkill", Skill)
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0", "--verbose"], deps=deps) == 5
    assert "state=mount mounted=False" in stdout.getvalue()
    assert "state=walk mounted=False" in stdout.getvalue()
    assert "TURNIN outcome=mount_failed reason=mount" in stdout.getvalue()
