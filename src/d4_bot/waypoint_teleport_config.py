from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config


@dataclass(frozen=True, slots=True)
class WaypointTeleportConfig:
    current_town: str
    dialog_timeout_seconds: float
    pin_timeout_seconds: float
    card_timeout_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.current_town, str) or not self.current_town.strip():
            raise ValueError("current_town must be non-empty")
        for key in ("dialog_timeout_seconds", "pin_timeout_seconds", "card_timeout_seconds"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")


def load_waypoint_teleport_config(config_dir: str | Path, season: str) -> WaypointTeleportConfig:
    directory = Path(config_dir)
    override = directory / "seasons" / season / "overrides.yaml"
    base = directory / "whisper_select.yaml"
    merged = load_layered_config(base, override) if override.exists() else load_layered_config(base)
    values = merged.get("waypoint_teleport")
    if not isinstance(values, dict):
        raise ValueError("waypoint_teleport must be a mapping")
    return WaypointTeleportConfig(**values)
