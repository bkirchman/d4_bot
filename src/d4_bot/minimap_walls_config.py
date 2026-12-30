from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from framework.contrib.config import load_layered_config

from d4_bot.detectors import load_rois


@dataclass(frozen=True, slots=True)
class DotColor:
    hue_range: tuple[int, int]
    saturation_min: int
    value_min: int


@dataclass(frozen=True, slots=True)
class RouterConfig:
    scroll_every_frames: int
    rekey_px: float
    min_confidence: float
    max_step_px: float
    spot_distance_px: float
    spot_spacing_px: float
    spot_radius_px: float
    spot_ttl_seconds: float
    spot_max_distance_px: float
    goal_candidates: int
    goal_track_px: float
    route_max_seconds: float
    route_max_stalls: int
    progress_reset_px: float
    engage_radius_px: float
    lost_scroll_reads: int
    max_spot_stalls: int
    max_route_images: int
    detour_min_px: float
    trail_spacing_px: float
    trail_max_points: int
    escape_min_trail_points: int
    escape_after_stalls: int
    escape_window_seconds: float
    escape_radius_px: float
    escape_distance_px: float
    escape_max_stalls: int
    escape_max_seconds: float
    escape_retry_seconds: float
    trap_seconds: float
    trap_radius_px: float
    stuck_image_seconds: float
    max_stuck_images: int
    roam_enabled: bool
    roam_after_seconds: float
    roam_border_px: float
    roam_trail_skip_px: float
    roam_reach_px: float
    roam_floor_radius_px: float
    roam_floor_ratio: float
    roam_pale_min_area: int

    def __post_init__(self) -> None:
        integers = ("scroll_every_frames", "goal_candidates", "route_max_stalls", "lost_scroll_reads",
                    "max_spot_stalls", "max_route_images", "trail_max_points", "escape_min_trail_points",
                    "escape_after_stalls", "escape_max_stalls", "max_stuck_images", "roam_pale_min_area")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "roam_enabled":
                if type(value) is not bool:
                    raise ValueError("router roam_enabled must be a boolean")
            elif field.name in integers:
                if type(value) is not int or value < 1:
                    raise ValueError(f"router {field.name} must be a positive integer")
            elif (isinstance(value, bool) or not isinstance(value, (int, float))
                  or not math.isfinite(value) or value <= 0):
                raise ValueError(f"router {field.name} must be a finite positive number")


@dataclass(frozen=True, slots=True)
class MinimapWallsConfig:
    roi: tuple[int, int, int, int]
    blur_kernel: int
    open_kernel: int
    player_radius_px: int
    dot_colors: tuple[DotColor, ...]
    dot_dilate_px: int
    clarity_min: float
    wall_edge_max: float
    cell_px: int
    wall_margin_px: int
    player_free_px: int
    goal_snap_px: int
    lookahead_px: int
    outline_value_max: int
    outline_open_px: int
    outline_dilate_px: int
    shift_patch_px: int
    shift_patch_x: tuple[int, ...]
    shift_patch_y: tuple[int, ...]
    shift_search_px: int
    shift_patch_min_std: float
    shift_match_min: float
    shift_min_patches: int
    shift_agree_px: float
    router: RouterConfig

    def __post_init__(self) -> None:
        if not isinstance(self.router, RouterConfig):
            raise ValueError("router must be a RouterConfig")
        for name in ("blur_kernel", "open_kernel"):
            value = getattr(self, name)
            if type(value) is not int or value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")
        for name in ("cell_px", "lookahead_px", "shift_patch_px", "shift_search_px", "shift_min_patches"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("player_radius_px", "dot_dilate_px", "wall_margin_px", "player_free_px", "goal_snap_px",
                     "outline_value_max", "outline_open_px", "outline_dilate_px"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("shift_patch_min_std", "shift_agree_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        for name, size in (("shift_patch_x", self.roi[2]), ("shift_patch_y", self.roi[3])):
            starts = getattr(self, name)
            if not starts or any(type(start) is not int or start < self.shift_search_px
                                 or start + self.shift_patch_px + self.shift_search_px > size for start in starts):
                raise ValueError(f"{name} patches and their search area must lie inside the minimap")
        if self.shift_search_px < self.router.rekey_px + self.router.max_step_px:
            raise ValueError("shift_search_px must be at least router rekey_px + max_step_px")
        for name in ("clarity_min", "wall_edge_max", "shift_match_min"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not self.dot_colors:
            raise ValueError("dot_colors must not be empty")


def _dot_color(value: Any) -> DotColor:
    if not isinstance(value, dict) or set(value) != {"hue_range", "saturation_min", "value_min"}:
        raise ValueError("dot_colors entries need hue_range, saturation_min and value_min")
    hue = value["hue_range"]
    if not isinstance(hue, list) or len(hue) != 2 or any(type(item) is not int or not 0 <= item <= 179 for item in hue):
        raise ValueError("hue_range must be two hues from 0 to 179")
    for name in ("saturation_min", "value_min"):
        if type(value[name]) is not int or not 0 <= value[name] <= 255:
            raise ValueError(f"{name} must be an integer from 0 to 255")
    return DotColor((hue[0], hue[1]), value["saturation_min"], value["value_min"])


def load_minimap_walls_values(config_dir: str | Path) -> dict[str, Any]:
    values = load_layered_config(Path(config_dir) / "minimap_walls.yaml").get("minimap_walls")
    if not isinstance(values, dict):
        raise ValueError("minimap_walls must be a mapping")
    return values


def load_minimap_walls_config(config_dir: str | Path) -> MinimapWallsConfig:
    values = load_minimap_walls_values(config_dir)
    required = {field.name for field in fields(MinimapWallsConfig)} - {"roi"}
    if required - values.keys():
        raise ValueError(f"minimap_walls missing keys: {sorted(required - values.keys())}")
    if not isinstance(values["dot_colors"], list):
        raise ValueError("dot_colors must be a list")
    router = values["router"]
    if not isinstance(router, dict) or set(router) != {field.name for field in fields(RouterConfig)}:
        raise ValueError(f"router needs exactly these keys: {[field.name for field in fields(RouterConfig)]}")
    patches = ("shift_patch_x", "shift_patch_y")
    if not all(isinstance(values[name], list) for name in patches):
        raise ValueError("shift_patch_x and shift_patch_y must be lists")
    return MinimapWallsConfig(
        roi=load_rois(Path(config_dir) / "rois.yaml")["minimap"],
        dot_colors=tuple(_dot_color(item) for item in values["dot_colors"]),
        router=RouterConfig(**router),
        **{name: tuple(values[name]) for name in patches},
        **{name: values[name] for name in required if name not in ("dot_colors", "router", *patches)},
    )
