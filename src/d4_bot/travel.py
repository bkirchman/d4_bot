from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config


@dataclass(frozen=True, slots=True)
class TravelConfig:
    min_navigate_dwell_ticks: int
    reengage_cooldown_ticks: int
    travel_timeout_seconds: float
    max_combat_timeouts: int
    history_capacity: int
    record_output_dir: str

    def __post_init__(self) -> None:
        for name in ("min_navigate_dwell_ticks", "reengage_cooldown_ticks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"travel config '{name}' must be a non-negative integer")
        if (
            isinstance(self.travel_timeout_seconds, bool)
            or not isinstance(self.travel_timeout_seconds, (int, float))
            or not math.isfinite(self.travel_timeout_seconds)
            or self.travel_timeout_seconds <= 0
        ):
            raise ValueError("travel config 'travel_timeout_seconds' must be a finite number greater than 0")
        if isinstance(self.max_combat_timeouts, bool) or not isinstance(self.max_combat_timeouts, int) or self.max_combat_timeouts < 1:
            raise ValueError("travel config 'max_combat_timeouts' must be an integer at least 1")
        if isinstance(self.history_capacity, bool) or not isinstance(self.history_capacity, int) or self.history_capacity < 1:
            raise ValueError("travel config 'history_capacity' must be an integer at least 1")
        if not isinstance(self.record_output_dir, str) or not self.record_output_dir.strip():
            raise ValueError("travel config 'record_output_dir' must be a non-empty string")


def load_travel_config(config_dir: str | Path, season: str) -> TravelConfig:
    config_dir = Path(config_dir)
    base_path = config_dir / "travel.yaml"
    overrides_path = config_dir / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(base_path, overrides_path) if overrides_path.exists() else load_layered_config(base_path)
    values = merged.get("travel")
    if not isinstance(values, dict):
        raise ValueError("travel config 'travel' must be a mapping")
    keys = (
        "min_navigate_dwell_ticks",
        "reengage_cooldown_ticks",
        "travel_timeout_seconds",
        "max_combat_timeouts",
        "history_capacity",
        "record_output_dir",
    )
    for key in keys:
        if key not in values:
            raise ValueError(f"travel config missing required key '{key}'")
    return TravelConfig(**{key: values[key] for key in keys})
