from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

from framework.contrib.config import load_layered_config

from d4_bot.travel import TravelConfig


@dataclass(frozen=True, slots=True)
class ClearConfig:
    respawn_wait_seconds: float
    pursue_stop_radius_px: int
    silenced_confirm_reads: int
    record_output_dir: str
    travel: TravelConfig
    stall_exclusion_seconds: float
    stall_exclusion_degrees: float
    max_wall_exclusions: int = 8
    navigation_overrides: dict = field(default_factory=dict)
    seed_walk_max_seconds: float = 12.0
    objective_fresh_seconds: float = 5.0
    seed_walk_enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.seed_walk_enabled) is not bool:
            raise ValueError("clear config 'seed_walk_enabled' must be a boolean")
        value = self.respawn_wait_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("clear config 'respawn_wait_seconds' must be a finite number greater than 0")
        if isinstance(self.pursue_stop_radius_px, bool) or not isinstance(self.pursue_stop_radius_px, int) or self.pursue_stop_radius_px < 0:
            raise ValueError("clear config 'pursue_stop_radius_px' must be a non-negative integer")
        if isinstance(self.silenced_confirm_reads, bool) or not isinstance(self.silenced_confirm_reads, int) or self.silenced_confirm_reads < 1:
            raise ValueError("clear config 'silenced_confirm_reads' must be an integer at least 1")
        if not isinstance(self.record_output_dir, str) or not self.record_output_dir.strip():
            raise ValueError("clear config 'record_output_dir' must be a non-empty string")
        if not isinstance(self.travel, TravelConfig):
            raise ValueError("clear config 'travel' must be a TravelConfig")
        for name in ("stall_exclusion_seconds", "stall_exclusion_degrees"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"clear config '{name}' must be a finite positive number")
        value = self.seed_walk_max_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("clear config 'seed_walk_max_seconds' must be a finite number greater than 0")
        if self.stall_exclusion_degrees > 180:
            raise ValueError("clear config 'stall_exclusion_degrees' must be at most 180")
        value = self.objective_fresh_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("clear config 'objective_fresh_seconds' must be a finite positive number")
        if type(self.max_wall_exclusions) is not int or self.max_wall_exclusions < 0:
            raise ValueError("clear config 'max_wall_exclusions' must be a non-negative integer")
        if not isinstance(self.navigation_overrides, dict):
            raise ValueError("clear config 'navigation_overrides' must be a mapping")
        for key in self.navigation_overrides:
            if key not in ("stuck_window_seconds", "recovery_reapproach_offsets_degrees"):
                raise ValueError(f"unknown clear navigation override '{key}'")
        seconds = self.navigation_overrides.get("stuck_window_seconds")
        if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                                    or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("clear navigation_overrides 'stuck_window_seconds' must be positive")
        offsets = self.navigation_overrides.get("recovery_reapproach_offsets_degrees")
        if offsets is not None and (not isinstance(offsets, list) or not offsets or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < abs(v) < 180
            for v in offsets
        )):
            raise ValueError("invalid clear navigation_overrides 'recovery_reapproach_offsets_degrees'")


def load_clear_config(config_dir: str | Path, season: str) -> ClearConfig:
    config_dir = Path(config_dir)
    base = config_dir / "clear.yaml"
    overrides = config_dir / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(base, overrides) if overrides.exists() else load_layered_config(base)
    values = merged.get("clear")
    if not isinstance(values, dict):
        raise ValueError("clear config 'clear' must be a mapping")
    keys = ("respawn_wait_seconds", "pursue_stop_radius_px", "silenced_confirm_reads", "record_output_dir", "travel",
            "stall_exclusion_seconds", "stall_exclusion_degrees", "max_wall_exclusions", "navigation_overrides",
            "seed_walk_max_seconds", "objective_fresh_seconds", "seed_walk_enabled")
    for key in keys:
        if key not in values:
            raise ValueError(f"clear config missing required key '{key}'")
    travel = values["travel"]
    if not isinstance(travel, dict):
        raise ValueError("clear config 'travel' must be a mapping")
    travel_keys = ("min_navigate_dwell_ticks", "reengage_cooldown_ticks", "travel_timeout_seconds",
                   "max_combat_timeouts", "history_capacity", "record_output_dir")
    for key in travel_keys:
        if key not in travel:
            raise ValueError(f"travel config missing required key '{key}'")
    return ClearConfig(**{key: values[key] for key in keys if key != "travel"},
                       travel=TravelConfig(**{key: travel[key] for key in travel_keys}))
