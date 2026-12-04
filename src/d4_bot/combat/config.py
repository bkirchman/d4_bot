from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from framework.contrib.config import load_layered_config


@dataclass(frozen=True, slots=True)
class CombatConfig:
    loadout_path: Path
    opener_settle_seconds: float
    idle_clear_seconds: float
    engagement_timeout_seconds: float
    kill_verify_extra_ticks: int
    max_engagements: int | None
    detectors: tuple[str, ...]
    history_capacity: int
    record_output_dir: str
    aim_threshold_degrees: float
    aim_stick_magnitude: int
    aim_move_duration_ms: int
    stall_window_seconds: float
    stall_min_change_px: int
    stall_ignore_seconds: float
    far_dot_px: float
    far_stall_window_seconds: float
    static_stall_window_seconds: float
    static_distance_tolerance_px: float
    static_count_tolerance: int
    minimap_sample_ticks: int
    minimap_sample_cap: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.aim_threshold_degrees, bool)
            or not isinstance(self.aim_threshold_degrees, (int, float))
            or not math.isfinite(self.aim_threshold_degrees)
            or not 0 <= self.aim_threshold_degrees <= 180
        ):
            raise ValueError("combat config 'aim_threshold_degrees' must be finite and between 0 and 180")
        for name in ("aim_stick_magnitude", "aim_move_duration_ms", "stall_min_change_px",
                     "minimap_sample_ticks", "minimap_sample_cap"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"combat config '{name}' must be an integer at least 1")
        for name in ("opener_settle_seconds", "idle_clear_seconds", "engagement_timeout_seconds",
                     "stall_window_seconds", "stall_ignore_seconds", "far_dot_px", "far_stall_window_seconds",
                     "static_stall_window_seconds", "static_distance_tolerance_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"combat config '{name}' must be a finite number")
            if name in ("opener_settle_seconds", "static_distance_tolerance_px"):
                if value < 0:
                    raise ValueError(f"combat config '{name}' must be non-negative")
            elif value <= 0:
                raise ValueError(f"combat config '{name}' must be positive")
        if (isinstance(self.static_count_tolerance, bool) or not isinstance(self.static_count_tolerance, int)
                or self.static_count_tolerance < 0):
            raise ValueError("combat config 'static_count_tolerance' must be a non-negative integer")
        if (
            isinstance(self.kill_verify_extra_ticks, bool)
            or not isinstance(self.kill_verify_extra_ticks, int)
            or self.kill_verify_extra_ticks < 0
        ):
            raise ValueError("combat config 'kill_verify_extra_ticks' must be a non-negative integer")
        if self.max_engagements is not None and (
            isinstance(self.max_engagements, bool)
            or not isinstance(self.max_engagements, int)
            or self.max_engagements < 1
        ):
            raise ValueError("combat config 'max_engagements' must be null or an integer at least 1")
        if (
            not isinstance(self.detectors, tuple)
            or not self.detectors
            or any(not isinstance(name, str) or not name.strip() for name in self.detectors)
            or len(set(self.detectors)) != len(self.detectors)
        ):
            raise ValueError("combat config 'detectors' must contain non-empty unique strings")
        if (
            isinstance(self.history_capacity, bool)
            or not isinstance(self.history_capacity, int)
            or self.history_capacity < 1
        ):
            raise ValueError("combat config 'history_capacity' must be an integer at least 1")
        if not isinstance(self.record_output_dir, str) or not self.record_output_dir.strip():
            raise ValueError("combat config 'record_output_dir' must be a non-empty string")


def load_combat_config(config_dir: str | Path, season: str) -> CombatConfig:
    config_dir = Path(config_dir)
    merged = load_layered_config(
        config_dir / "combat.yaml", config_dir / "seasons" / season / "overrides.yaml"
    )
    values = merged.get("combat")
    if not isinstance(values, dict):
        raise ValueError("combat config 'combat' must be a mapping")
    keys = (
        "loadout_path", "opener_settle_seconds", "idle_clear_seconds",
        "engagement_timeout_seconds", "kill_verify_extra_ticks", "max_engagements",
        "detectors", "history_capacity", "record_output_dir",
        "aim_threshold_degrees", "aim_stick_magnitude", "aim_move_duration_ms",
        "stall_window_seconds", "stall_min_change_px", "stall_ignore_seconds",
        "far_dot_px", "far_stall_window_seconds",
        "static_stall_window_seconds", "static_distance_tolerance_px", "static_count_tolerance",
        "minimap_sample_ticks", "minimap_sample_cap",
    )
    for key in keys:
        if key not in values:
            raise ValueError(f"combat config missing required key '{key}'")
    if not isinstance(values["loadout_path"], str):
        raise ValueError("combat config 'loadout_path' must be a string")
    if not isinstance(values["detectors"], list):
        raise ValueError("combat config 'detectors' must be a non-empty list of unique strings")
    return CombatConfig(
        loadout_path=(config_dir / values["loadout_path"]).resolve(),
        opener_settle_seconds=values["opener_settle_seconds"],
        idle_clear_seconds=values["idle_clear_seconds"],
        engagement_timeout_seconds=values["engagement_timeout_seconds"],
        kill_verify_extra_ticks=values["kill_verify_extra_ticks"],
        max_engagements=values["max_engagements"],
        detectors=tuple(values["detectors"]),
        history_capacity=values["history_capacity"],
        record_output_dir=values["record_output_dir"],
        aim_threshold_degrees=values["aim_threshold_degrees"],
        aim_stick_magnitude=values["aim_stick_magnitude"],
        aim_move_duration_ms=values["aim_move_duration_ms"],
        stall_window_seconds=values["stall_window_seconds"],
        stall_min_change_px=values["stall_min_change_px"],
        stall_ignore_seconds=values["stall_ignore_seconds"],
        far_dot_px=values["far_dot_px"],
        far_stall_window_seconds=values["far_stall_window_seconds"],
        static_stall_window_seconds=values["static_stall_window_seconds"],
        static_distance_tolerance_px=values["static_distance_tolerance_px"],
        static_count_tolerance=values["static_count_tolerance"],
        minimap_sample_ticks=values["minimap_sample_ticks"],
        minimap_sample_cap=values["minimap_sample_cap"],
    )
