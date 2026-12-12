from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config
from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.state import GameState


@dataclass(frozen=True, slots=True)
class SurvivalConfig:
    left_world_seconds: float

    def __post_init__(self) -> None:
        _validate_seconds("left_world_seconds", self.left_world_seconds, allow_zero=False)


def load_survival_config(config_dir: str | Path, season: str) -> SurvivalConfig:
    """Load survival settings with the same section/season layering as navigation."""
    config_dir = Path(config_dir)
    base_path = config_dir / "survival.yaml"
    overrides_path = config_dir / "seasons" / season / "overrides.yaml"
    if not base_path.exists():
        raise ValueError(f"survival config file not found: {base_path}")
    if overrides_path.exists():
        merged = load_layered_config(base_path, overrides_path)
    else:
        merged = load_layered_config(base_path)
    values = merged["survival"] if isinstance(merged.get("survival"), dict) else merged
    if "left_world_seconds" not in values:
        raise ValueError("survival config missing required key 'left_world_seconds'")
    return SurvivalConfig(left_world_seconds=values["left_world_seconds"])


class SurvivalReflex:
    """Shared terminal checks and health-low potion policy, driven by frame timestamps."""

    def __init__(
        self,
        commands: CommandRegistry,
        potion_command: str | None,
        potion_cooldown_seconds: float,
        left_world_seconds: float | None,
    ) -> None:
        if potion_command is not None and potion_command not in commands:
            raise ValueError(f"survival uses unknown potion command '{potion_command}'")
        _validate_seconds("potion_cooldown_seconds", potion_cooldown_seconds, allow_zero=True)
        if left_world_seconds is not None:
            _validate_seconds("left_world_seconds", left_world_seconds, allow_zero=False)
        self._commands = commands
        self._potion_command = potion_command
        self._potion_cooldown_seconds = potion_cooldown_seconds
        self._left_world_seconds = left_world_seconds
        self._last_potion_timestamp: float | None = None
        self._potions_used = 0
        self._terminal_reason: str | None = None
        self._not_in_world_since: float | None = None
        self._expected_absence_until: float | None = None

    @property
    def potions_used(self) -> int:
        return self._potions_used

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    @property
    def not_in_world_since(self) -> float | None:
        return self._not_in_world_since

    @property
    def expected_absence_until(self) -> float | None:
        return self._expected_absence_until

    def expect_absence_until(self, timestamp: float) -> None:
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError("expected absence deadline must be a finite timestamp")
        self._expected_absence_until = timestamp

    def clear_expected_absence(self) -> None:
        self._expected_absence_until = None

    def clear_left_world(self) -> None:
        if self._terminal_reason != "left_world":
            raise ValueError("can only clear a left_world terminal")
        self._terminal_reason = None
        self._not_in_world_since = None

    def check_terminal(self, frame: StampedFrame, state: GameState) -> str | None:
        """Return a sticky death/left-world reason, resetting interrupted absence streaks."""
        if self._terminal_reason is not None:
            return self._terminal_reason
        if state.screen_mode in ("IN_WORLD", "DEATH"):
            self._not_in_world_since = None
            if state.screen_mode == "DEATH":
                self._terminal_reason = "character_dead"
        elif (
            state.screen_mode in ("MENU_OTHER", "MAP", "UNKNOWN")
            and self._expected_absence_until is not None
            and frame.timestamp < self._expected_absence_until
        ):
            self._not_in_world_since = None
        elif (
            self._left_world_seconds is not None
            and state.screen_mode in ("MENU_OTHER", "MAP", "UNKNOWN")
        ):
            if self._not_in_world_since is None:
                self._not_in_world_since = frame.timestamp
            if frame.timestamp - self._not_in_world_since >= self._left_world_seconds:
                self._terminal_reason = "left_world"
        return self._terminal_reason

    def maybe_potion(self, frame: StampedFrame, state: GameState) -> Action | None:
        """Emit the configured potion on low health when its timestamp cooldown permits."""
        if (
            self._potion_command is None
            or not state.health_low
            or (
                self._last_potion_timestamp is not None
                and frame.timestamp - self._last_potion_timestamp < self._potion_cooldown_seconds
            )
        ):
            return None
        action = Action(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            payload=dict(self._commands.get(self._potion_command)()),
        )
        self._last_potion_timestamp = frame.timestamp
        self._potions_used += 1
        return action


def _validate_seconds(name: str, value: float, *, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (not allow_zero and value == 0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}")
