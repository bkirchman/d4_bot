from __future__ import annotations

from pathlib import Path

import pytest

from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]


class Screen:
    mounted_evidence = ("horse",)
    last_inference_frame_id = 4

    def __init__(self, mode: str, mounted: bool) -> None:
        self.mode = mode
        self.mounted = mounted

    def update(self, frame: StampedFrame) -> ScreenModeResult:
        return ScreenModeResult(self.mode, self.mode, ("horse",) if self.mounted else ())


class Color:
    last_inference_frame_id = 2

    def __init__(self, value: bool | None) -> None:
        self.value = value

    def update(self, frame: StampedFrame) -> bool | None:
        return self.value


@pytest.mark.parametrize("mode,mounted,colored,expected", [
    ("IN_WORLD", False, False, True), ("IN_WORLD", False, True, False),
    ("IN_WORLD", False, None, False), ("IN_WORLD", True, False, False),
    ("MAP", False, False, False), ("UNKNOWN", False, False, False),
])
def test_town_requires_world_unmounted_and_uncolored(mode: str, mounted: bool, colored: bool | None, expected: bool) -> None:
    updater = GameStateUpdater(
        {"screen_mode": Screen(mode, mounted), "skill_bar_color": Color(colored)},
        load_health_config(ROOT / "configs", "s09"),
    )
    state = updater.update(StampedFrame(4, 0, None))
    assert state.skill_bar_colored is colored
    assert state.in_town is expected
    assert state.in_town_frame_id == (2 if colored is not None else None)


def test_missing_color_detector_preserves_defaults() -> None:
    updater = GameStateUpdater({"screen_mode": Screen("IN_WORLD", False)}, load_health_config(ROOT / "configs", "s09"))
    state = updater.update(StampedFrame(4, 0, None))
    assert state.skill_bar_colored is None and not state.in_town and state.in_town_frame_id is None


def test_invalid_color_result_rejected() -> None:
    updater = GameStateUpdater(
        {"screen_mode": Screen("IN_WORLD", False), "skill_bar_color": lambda frame: "false"},
        load_health_config(ROOT / "configs", "s09"),
    )
    with pytest.raises(TypeError, match="skill_bar_color"):
        updater.update(StampedFrame(4, 0, None))
