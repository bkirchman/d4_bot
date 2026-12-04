from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config
from framework.contrib.content_loops import CommandRegistry

from d4_bot.map_config import MapConfig, load_map_config
from d4_bot.turnin_walk import WalkConfig, load_walk_config


@dataclass(frozen=True, slots=True)
class MountConfig:
    enabled: bool
    command: str
    confirm_seconds: float
    retry_presses: int

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("mount enabled must be a bool")
        if not isinstance(self.command, str) or not self.command:
            raise ValueError("mount command must be a non-empty string")
        if (isinstance(self.confirm_seconds, bool) or not isinstance(self.confirm_seconds, (int, float))
                or not math.isfinite(self.confirm_seconds) or self.confirm_seconds <= 0):
            raise ValueError("mount confirm_seconds must be a finite positive number")
        if (isinstance(self.retry_presses, bool) or not isinstance(self.retry_presses, int)
                or self.retry_presses < 0):
            raise ValueError("mount retry_presses must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class TurnInConfig:
    walk: WalkConfig
    mount: MountConfig
    interact_wait_seconds: float
    dialog_open_seconds: float
    reward_total_seconds: float
    close_wait_seconds: float
    session_max_seconds: float
    favors_check: bool
    favors_max_after: int
    map_config: MapConfig | None

    def __post_init__(self) -> None:
        for key in ("interact_wait_seconds", "dialog_open_seconds", "reward_total_seconds",
                    "close_wait_seconds", "session_max_seconds"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
        if not isinstance(self.favors_check, bool):
            raise ValueError("favors_check must be a bool")
        if (isinstance(self.favors_max_after, bool) or not isinstance(self.favors_max_after, int)
                or not 0 <= self.favors_max_after <= 10):
            raise ValueError("favors_max_after must be an integer between 0 and 10")
        if self.favors_check and self.map_config is None:
            raise ValueError("favors_check requires map config")

    def validate_commands(self, commands: CommandRegistry) -> None:
        if self.mount.command not in commands:
            raise ValueError(f"turnin config uses unknown command '{self.mount.command}'")
        for name in ("press_a", "menu_up", "menu_down"):
            if name not in commands:
                raise ValueError(f"turnin config uses unknown command '{name}'")
        if self.favors_check:
            assert self.map_config is not None
            self.map_config.validate_commands(commands)


def load_turnin_config(config_dir: str | Path, season: str) -> TurnInConfig:
    directory = Path(config_dir)
    path = directory / "turnin.yaml"
    overrides = directory / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(path, overrides) if overrides.exists() else load_layered_config(path)
    sections = ("mount", "timeouts", "verify")
    for section in sections:
        if not isinstance(merged.get(section), dict):
            raise ValueError(f"turnin config '{section}' must be a mapping")
    keys = {
        "mount": ("enabled", "command", "confirm_seconds", "retry_presses"),
        "timeouts": ("interact_wait_seconds", "dialog_open_seconds", "reward_total_seconds",
                     "close_wait_seconds", "session_max_seconds"),
        "verify": ("favors_check", "favors_max_after"),
    }
    values = {}
    mount_values = {}
    for section, names in keys.items():
        for name in names:
            if name not in merged[section]:
                raise ValueError(f"turnin config missing required key '{name}'")
            (mount_values if section == "mount" else values)[name] = merged[section][name]
    walk = load_walk_config(path, directory / "buttons.yaml")
    favors_check = values["favors_check"]
    return TurnInConfig(
        walk=walk, mount=MountConfig(**mount_values),
        map_config=load_map_config(directory, season) if favors_check is True else None, **values,
    )
