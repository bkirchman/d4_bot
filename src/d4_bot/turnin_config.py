from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config
from framework.contrib.content_loops import CommandRegistry

from d4_bot.map_config import MapConfig, load_map_config
from d4_bot.turnin_walk import WalkConfig, load_walk_config


@dataclass(frozen=True, slots=True)
class TurnInConfig:
    walk: WalkConfig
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
    sections = ("timeouts", "verify")
    for section in sections:
        if not isinstance(merged.get(section), dict):
            raise ValueError(f"turnin config '{section}' must be a mapping")
    keys = {
        "timeouts": ("interact_wait_seconds", "dialog_open_seconds", "reward_total_seconds",
                     "close_wait_seconds", "session_max_seconds"),
        "verify": ("favors_check", "favors_max_after"),
    }
    values = {}
    for section, names in keys.items():
        for name in names:
            if name not in merged[section]:
                raise ValueError(f"turnin config missing required key '{name}'")
            values[name] = merged[section][name]
    walk = load_walk_config(path, directory / "buttons.yaml")
    favors_check = values["favors_check"]
    return TurnInConfig(
        walk=walk, map_config=load_map_config(directory, season) if favors_check is True else None, **values,
    )
