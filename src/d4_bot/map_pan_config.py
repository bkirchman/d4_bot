from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from framework.contrib.config import load_layered_config


def _number(value: Any, name: str, *, minimum: float = 0, inclusive: bool = False) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum or (not inclusive and value == minimum)):
        raise ValueError(f"map pan config '{name}' must be a finite number in the allowed range")
    return float(value)


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= 2147483647:
        raise ValueError(f"map pan config '{name}' must be an integer in the allowed range")
    return value


@dataclass(frozen=True, slots=True)
class PanSpeed:
    tap_speed_px_s: float
    hold_v0: float
    hold_cap: float
    hold_ramp_s: float

    def __post_init__(self) -> None:
        for name in ("tap_speed_px_s", "hold_v0", "hold_cap", "hold_ramp_s"):
            _number(getattr(self, name), name)
        if self.hold_cap < self.hold_v0:
            raise ValueError("map pan config hold_cap must be at least hold_v0")


@dataclass(frozen=True, slots=True)
class MapPanConfig:
    far_taps: int
    near_taps: int
    max_zoom_taps: int
    pan_settle_frames: int
    zoom_settle_frames: int
    loop_margin_frames: int
    far: PanSpeed
    near: PanSpeed
    min_push_ms: int
    max_push_ms: int
    max_hold_ms: int
    gain: float
    coarse_radius_px: float
    near_radius_px: float
    snap_jump_factor: float
    max_pushes: int
    max_seconds: float
    max_no_progress: int
    neighbours_radius_px: float

    def __post_init__(self) -> None:
        for name in ("far_taps", "near_taps", "pan_settle_frames", "zoom_settle_frames", "loop_margin_frames"):
            _integer(getattr(self, name), name, minimum=0)
        for name in ("max_zoom_taps", "min_push_ms", "max_push_ms", "max_hold_ms", "max_pushes", "max_no_progress"):
            _integer(getattr(self, name), name)
        for name in ("gain", "coarse_radius_px", "near_radius_px", "snap_jump_factor",
                     "max_seconds", "neighbours_radius_px"):
            _number(getattr(self, name), name)
        if not isinstance(self.far, PanSpeed) or not isinstance(self.near, PanSpeed):
            raise ValueError("map pan config levels must contain FAR and NEAR speeds")
        if max(self.far_taps, self.near_taps) > self.max_zoom_taps:
            raise ValueError("map pan config tap counts must not exceed max_zoom_taps")
        if not self.min_push_ms <= self.max_push_ms <= self.max_hold_ms:
            raise ValueError("map pan config push limits must be ordered")
        if self.gain > 1 or self.snap_jump_factor <= 1:
            raise ValueError("map pan config gain must be at most 1 and snap_jump_factor greater than 1")
        if self.near_radius_px > self.coarse_radius_px:
            raise ValueError("map pan config near_radius_px must not exceed coarse_radius_px")


def load_map_pan_config(config_dir: str | Path, season: str) -> MapPanConfig:
    directory = Path(config_dir)
    base = directory / "map_pan.yaml"
    overrides = directory / "seasons" / season / "overrides.yaml"
    merged = load_layered_config(base, overrides) if overrides.exists() else load_layered_config(base)
    values = merged.get("map_pan")
    if not isinstance(values, dict):
        raise ValueError("map pan config 'map_pan' must be a mapping")
    levels = values.get("levels")
    if not isinstance(levels, dict):
        raise ValueError("map pan config 'levels' must be a mapping")
    speed_keys = ("tap_speed_px_s", "hold_v0", "hold_cap", "hold_ramp_s")
    def speed(level: str) -> PanSpeed:
        data = levels.get(level)
        if not isinstance(data, dict):
            raise ValueError(f"map pan config level '{level}' must be a mapping")
        for key in speed_keys:
            if key not in data:
                raise ValueError(f"map pan config level '{level}' missing required key '{key}'")
        return PanSpeed(**{key: data[key] for key in speed_keys})
    keys = tuple(name for name in MapPanConfig.__dataclass_fields__ if name not in ("far", "near"))
    for key in keys:
        if key not in values:
            raise ValueError(f"map pan config missing required key '{key}'")
    return MapPanConfig(far=speed("FAR"), near=speed("NEAR"), **{key: values[key] for key in keys})
