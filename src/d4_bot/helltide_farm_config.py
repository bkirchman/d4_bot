from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from framework.contrib.config import load_layered_config

from d4_bot.fake_enemies import FakeEnemyConfig
from d4_bot.travel import TravelConfig


@dataclass(frozen=True, slots=True)
class HelltideFarmConfig:
    cinder_target: int
    time_cap_seconds: float
    no_progress_seconds: float
    panel_missing_reads: int
    panel_missing_seconds: float
    ended_timer_seconds: float
    max_restarts: int
    restart_window_seconds: float
    revive_delay_seconds: float
    revive_retry_seconds: float
    revive_attempts: int
    world_return_seconds: float
    world_return_timeout_seconds: float
    max_deaths: int
    town_gap_seconds: float
    town_give_up_seconds: float
    town_attempts: int
    status_interval_seconds: float
    pursue_stop_radius_px: int
    stall_exclusion_seconds: float
    stall_exclusion_degrees: float
    max_wall_exclusions: int
    routing_enabled: bool
    navigation_overrides: dict[str, Any]
    travel: TravelConfig
    fake_enemies: FakeEnemyConfig
    def __post_init__(self) -> None:
        for name in ("cinder_target", "panel_missing_reads", "revive_attempts", "town_attempts"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_restarts", "max_deaths", "pursue_stop_radius_px", "max_wall_exclusions"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("time_cap_seconds", "no_progress_seconds", "panel_missing_seconds", "ended_timer_seconds", "restart_window_seconds",
                     "revive_delay_seconds", "revive_retry_seconds", "world_return_seconds",
                     "world_return_timeout_seconds", "town_gap_seconds",
                     "town_give_up_seconds", "status_interval_seconds",
                     "stall_exclusion_seconds", "stall_exclusion_degrees"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if self.stall_exclusion_degrees > 180:
            raise ValueError("stall_exclusion_degrees must be at most 180")
        if type(self.routing_enabled) is not bool:
            raise ValueError("routing_enabled must be a boolean")
        if not isinstance(self.navigation_overrides, dict) or set(self.navigation_overrides) - {
                "recovery_reapproach_offsets_degrees", "stuck_window_seconds"}:
            raise ValueError("invalid navigation_overrides")
        window = self.navigation_overrides.get("stuck_window_seconds")
        if window is not None and (isinstance(window, bool) or not isinstance(window, (int, float))
                                   or not math.isfinite(window) or window <= 0):
            raise ValueError("invalid navigation override stuck_window_seconds")
        offsets = self.navigation_overrides.get("recovery_reapproach_offsets_degrees")
        if offsets is not None and (not isinstance(offsets, list) or not offsets or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or not 0 < abs(value) < 180 for value in offsets)):
            raise ValueError("invalid navigation override recovery_reapproach_offsets_degrees")
        if not isinstance(self.travel, TravelConfig):
            raise ValueError("travel must be a TravelConfig")
        if not isinstance(self.fake_enemies, FakeEnemyConfig):
            raise ValueError("fake_enemies must be a FakeEnemyConfig")


def load_helltide_farm_config(config_dir: str | Path, season: str) -> HelltideFarmConfig:
    directory = Path(config_dir)
    base = directory / "helltide_farm.yaml"
    override = directory / "seasons" / season / "overrides.yaml"
    values = (load_layered_config(base, override) if override.exists() else load_layered_config(base)).get("helltide_farm")
    if not isinstance(values, dict):
        raise ValueError("helltide_farm must be a mapping")
    required = {field.name for field in fields(HelltideFarmConfig)}
    if required - values.keys():
        raise ValueError(f"helltide_farm missing keys: {sorted(required - values.keys())}")
    for name in ("travel", "fake_enemies"):
        if not isinstance(values[name], dict):
            raise ValueError(f"helltide_farm {name} must be a mapping")
    fakes = values["fake_enemies"]
    if set(fakes) != {field.name for field in fields(FakeEnemyConfig)}:
        raise ValueError(f"fake_enemies needs exactly these keys: {[field.name for field in fields(FakeEnemyConfig)]}")
    nested = {"travel": TravelConfig(**values["travel"]), "fake_enemies": FakeEnemyConfig(**fakes)}
    return HelltideFarmConfig(**{name: values[name] for name in required if name not in nested}, **nested)
