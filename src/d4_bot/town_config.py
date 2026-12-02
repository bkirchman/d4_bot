from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config
from framework.contrib.content_loops import CommandRegistry


@dataclass(frozen=True, slots=True)
class TownConfig:
    teleport_command: str
    leave_timeout_seconds: float
    arrive_timeout_seconds: float
    town_confirm_reads: int
    confirm_timeout_seconds: float
    session_max_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.teleport_command, str) or not self.teleport_command.strip():
            raise ValueError("town config 'teleport_command' must be a non-empty string")
        for name in ("leave_timeout_seconds", "arrive_timeout_seconds", "confirm_timeout_seconds", "session_max_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"town config '{name}' must be a finite number greater than 0")
        if isinstance(self.town_confirm_reads, bool) or not isinstance(self.town_confirm_reads, int) or self.town_confirm_reads < 1:
            raise ValueError("town config 'town_confirm_reads' must be an integer at least 1")
        if self.session_max_seconds < self.leave_timeout_seconds + self.arrive_timeout_seconds + self.confirm_timeout_seconds:
            raise ValueError("town config 'session_max_seconds' must cover the leave, arrive and confirm timeouts")

    def validate_commands(self, commands: CommandRegistry) -> None:
        if self.teleport_command not in commands:
            raise ValueError(f"town config uses unknown command '{self.teleport_command}'")


def load_town_config(config_dir: str | Path, season: str) -> TownConfig:
    config_dir = Path(config_dir)
    base_path = config_dir / "town.yaml"
    overrides_path = config_dir / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(base_path, overrides_path) if overrides_path.exists() else load_layered_config(base_path)
    values = merged.get("town")
    if not isinstance(values, dict):
        raise ValueError("town config 'town' must be a mapping")
    keys = (
        "teleport_command", "leave_timeout_seconds", "arrive_timeout_seconds",
        "town_confirm_reads", "confirm_timeout_seconds", "session_max_seconds",
    )
    for key in keys:
        if key not in values:
            raise ValueError(f"town config missing required key '{key}'")
    return TownConfig(**{key: values[key] for key in keys})
