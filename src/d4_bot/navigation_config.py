from __future__ import annotations

from pathlib import Path
import math
from typing import Any

from framework.contrib.config import load_layered_config


REQUIRED_NAV_CONFIG_KEYS = (
    "steering_command",
    "stick_magnitude",
    "search_grace_ticks",
    "arrival_confirm_ticks",
    "nav_arrow_only_arrival_backstop_ticks",
    "minimap_center_x",
    "minimap_center_y",
    "pin_homing_enabled",
    "pin_arrival_radius_px",
    "pin_arrival_confirm_ticks",
    "pin_progress_min_px",
    "pin_progress_window_ticks",
    "stuck_window_ticks",
    "stuck_quiet_fraction",
    "stuck_event_budget",
    "recovery_reverse_ticks",
    "recovery_interact_press_count",
    "recovery_interact_press_interval_ticks",
    "recovery_reapproach_offset_degrees",
    "recovery_reapproach_ticks",
    "emission_interval_ms",
    "burst_duration_ms",
    "significant_direction_change_degrees",
    "stale_direction_tolerance_ticks",
    "history_capacity",
)


def load_navigation_config(config_dir: str | Path, season: str) -> dict[str, Any]:
    config_dir = Path(config_dir)
    base_path = config_dir / "navigation.yaml"
    overrides_path = config_dir / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(base_path, overrides_path) if overrides_path.exists() else load_layered_config(base_path)
    if isinstance(merged.get("navigation"), dict):
        return dict(merged["navigation"])
    return dict(merged)


def _validate_required_navigation_keys(config: dict[str, Any]) -> None:
    for key in REQUIRED_NAV_CONFIG_KEYS:
        if key not in config:
            raise ValueError(f"navigation config missing required key '{key}'")
    validate_pin_homing_config(config)


def validate_pin_homing_config(config: dict[str, Any]) -> None:
    for key in ("minimap_center_x", "minimap_center_y", "pin_arrival_confirm_ticks", "pin_progress_window_ticks"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"navigation config {key} must be a positive integer")
    for key in ("pin_arrival_radius_px", "pin_progress_min_px"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"navigation config {key} must be a positive finite number")
    if not isinstance(config.get("pin_homing_enabled"), bool):
        raise ValueError("navigation config pin_homing_enabled must be a boolean")
