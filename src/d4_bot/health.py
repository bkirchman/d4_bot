from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from framework.contrib.config import load_layered_config


@dataclass(frozen=True, slots=True)
class HealthConfig:
    low_threshold: float
    release_threshold: float
    max_age_frames: int
    potion_cooldown_s: float
    screen_unknown_hold_frames: int

    def __post_init__(self) -> None:
        for name in ("low_threshold", "release_threshold", "potion_cooldown_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"health config '{name}' must be a finite number")
        if not 0 <= self.low_threshold <= 1 or not 0 <= self.release_threshold <= 1:
            raise ValueError("health thresholds must be between 0 and 1")
        if self.release_threshold < self.low_threshold:
            raise ValueError("health config release_threshold must be >= low_threshold")
        for name in ("max_age_frames", "screen_unknown_hold_frames"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"health config '{name}' must be a non-negative integer")
        if self.potion_cooldown_s < 0:
            raise ValueError("health config 'potion_cooldown_s' must be non-negative")


def load_health_config(config_dir: str | Path, season: str) -> HealthConfig:
    config_dir = Path(config_dir)
    merged = load_layered_config(
        config_dir / "health.yaml", config_dir / "seasons" / season / "overrides.yaml"
    )
    override = merged.get("health", {})
    if not isinstance(override, dict):
        raise ValueError("season override 'health' must be a mapping")
    values: dict[str, Any] = dict(merged)
    values.update(override)
    keys = (
        "low_threshold", "release_threshold", "max_age_frames",
        "potion_cooldown_s", "screen_unknown_hold_frames",
    )
    for key in keys:
        if key not in values:
            raise ValueError(f"health config missing required key '{key}'")
    return HealthConfig(
        low_threshold=values["low_threshold"],
        release_threshold=values["release_threshold"],
        max_age_frames=values["max_age_frames"],
        potion_cooldown_s=values["potion_cooldown_s"],
        screen_unknown_hold_frames=values["screen_unknown_hold_frames"],
    )
