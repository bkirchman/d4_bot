from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config
from framework.contrib.content_loops import CommandRegistry


@dataclass(frozen=True, slots=True)
class MapConfig:
    open_command: str
    close_command: str
    open_timeout_seconds: float
    read_timeout_seconds: float
    close_timeout_seconds: float
    favors_reads_required: int
    session_max_seconds: float

    def __post_init__(self) -> None:
        for name in ("open_command", "close_command"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"map config '{name}' must be a non-empty string")
        for name in ("open_timeout_seconds", "read_timeout_seconds", "close_timeout_seconds", "session_max_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"map config '{name}' must be a finite number greater than 0")
        if isinstance(self.favors_reads_required, bool) or not isinstance(self.favors_reads_required, int) or self.favors_reads_required < 1:
            raise ValueError("map config 'favors_reads_required' must be an integer at least 1")
        if self.session_max_seconds < self.open_timeout_seconds + self.read_timeout_seconds + self.close_timeout_seconds:
            raise ValueError("map config 'session_max_seconds' must cover the open, read and close timeouts")

    def validate_commands(self, commands: CommandRegistry) -> None:
        for name in (self.open_command, self.close_command):
            if name not in commands:
                raise ValueError(f"map config uses unknown command '{name}'")


def load_map_config(config_dir: str | Path, season: str) -> MapConfig:
    config_dir = Path(config_dir)
    base_path = config_dir / "map.yaml"
    overrides_path = config_dir / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(base_path, overrides_path) if overrides_path.exists() else load_layered_config(base_path)
    values = merged.get("map")
    if not isinstance(values, dict):
        raise ValueError("map config 'map' must be a mapping")
    keys = (
        "open_command", "close_command", "open_timeout_seconds", "read_timeout_seconds",
        "close_timeout_seconds", "favors_reads_required", "session_max_seconds",
    )
    for key in keys:
        if key not in values:
            raise ValueError(f"map config missing required key '{key}'")
    return MapConfig(**{key: values[key] for key in keys})
