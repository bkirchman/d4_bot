from __future__ import annotations

from pathlib import Path
from typing import Any

from framework.contrib.config import load_layered_config


REQUIRED_NAV_CONFIG_KEYS = (
    "steering_command",
    "stick_magnitude",
    "search_grace_ticks",
    "arrival_confirm_ticks",
    "nav_arrow_only_arrival_backstop_ticks",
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
