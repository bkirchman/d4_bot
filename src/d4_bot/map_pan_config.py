from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from framework.contrib.content_loops import CommandRegistry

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
    # Seed of the learned push speed; defaults to tap_speed_px_s.
    learned_prior_px_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("tap_speed_px_s", "hold_v0", "hold_cap", "hold_ramp_s"):
            _number(getattr(self, name), name)
        if self.learned_prior_px_s is not None:
            _number(self.learned_prior_px_s, "learned_prior_px_s")
        if self.hold_cap < self.hold_v0:
            raise ValueError("map pan config hold_cap must be at least hold_v0")

    @property
    def speed_prior_px_s(self) -> float:
        return self.tap_speed_px_s if self.learned_prior_px_s is None else self.learned_prior_px_s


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
    zoom_in_command: str
    zoom_out_command: str
    far_zoom_taps: int
    near_zoom_taps: int
    max_zoom_retries: int
    zoom_noop_tolerance: float
    zoom_stability_tolerance: float
    scale_roi: tuple[int, int, int, int]
    reticle_center: tuple[int, int]
    reticle_mask: tuple[int, int, int, int]
    scale_hud_masks: tuple[tuple[int, int, int, int], ...]
    target_lost_reads: int
    map_lost_reads: int
    confirm_reads: int
    association_radius_px: float
    wrong_card_max_pushes: int
    wrong_card_max_ms: int
    hold_threshold_px: float
    burst_ms: int
    resend_ms: int
    stick_magnitude: int
    max_compare_px: float
    speed_learning_gain: float
    progress_min_px: float
    zoom_tap_ratio_expected: float = 1.3
    zoom_tap_ratio_tolerance: float = 0.3
    zoom_in_expected_ratios: tuple[float, ...] = (1.622, 1.875, 2.398, 3.324)
    zoom_in_ratio_tolerance_fraction: float = 0.15
    zoom_stability_mad: float = 1.0
    zoom_unstable_mad: float = 4.0
    zoom_moved_ratio_delta: float = 0.1
    zoom_moved_stage1_inliers: int = 20
    card_mask_margin_px: int = 24
    card_mask_band: tuple[int, int, int, int] = (695, 55, 710, 605)
    card_band_confirm_reads: int = 2
    target_identity_radius_px: float = 60.0
    push_undershoot: float = 0.7
    ramp_min_s: float = 0.3
    # Association gate growth while odometry is invalid, as a fraction of the planned push distance.
    dead_reckoning_error_fraction: float = 0.5
    # Opt-in: pause map_hover/map_icons/screen_mode while the map moves (stop-and-look).
    phase_gate: bool = False
    rescue_zoom_taps: int | None = None
    fine_card_accept_radius_px: float = 25.0

    def __post_init__(self) -> None:
        if not isinstance(self.phase_gate, bool):
            raise ValueError("phase_gate must be a boolean")
        for name in ("far_taps", "near_taps", "pan_settle_frames", "zoom_settle_frames", "loop_margin_frames",
                     "max_zoom_retries", "near_zoom_taps"):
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
        _number(self.fine_card_accept_radius_px, "fine_card_accept_radius_px")
        if not self.near_radius_px <= self.fine_card_accept_radius_px <= self.neighbours_radius_px:
            raise ValueError("fine_card_accept_radius_px must be between near_radius_px and neighbours_radius_px")
        for name in ("far_zoom_taps", "target_lost_reads", "map_lost_reads", "confirm_reads",
                     "wrong_card_max_pushes", "wrong_card_max_ms", "burst_ms", "resend_ms", "stick_magnitude"):
            _integer(getattr(self, name), name)
        if self.far_zoom_taps != 1:
            raise ValueError("FAR must be one zoom-in tap after saturation")
        if (self.stick_magnitude > 100 or self.resend_ms >= self.burst_ms or self.wrong_card_max_ms > 400
                or self.wrong_card_max_ms < self.min_push_ms or self.confirm_reads < 2):
            raise ValueError("invalid stick magnitude, resend interval or wrong-card push limit")
        for name in ("zoom_noop_tolerance", "zoom_stability_tolerance", "zoom_tap_ratio_expected", "zoom_tap_ratio_tolerance",
                     "association_radius_px", "hold_threshold_px", "max_compare_px",
                     "speed_learning_gain", "progress_min_px"):
            _number(getattr(self, name), name)
        if (self.zoom_noop_tolerance >= 1 or self.zoom_stability_tolerance >= 1 or self.speed_learning_gain > 1
                or self.zoom_tap_ratio_expected <= 1 or self.max_compare_px > 80
                or self.zoom_tap_ratio_tolerance >= self.zoom_tap_ratio_expected
                or self.near_zoom_taps > self.max_zoom_taps):
            raise ValueError("invalid zoom, learning or comparison bound")
        ratios = self.zoom_in_expected_ratios
        if not isinstance(ratios, (tuple, list)) or not ratios:
            raise ValueError("zoom_in_expected_ratios must be a non-empty list")
        for ratio in ratios:
            if _number(ratio, "zoom_in_expected_ratios") <= 1:
                raise ValueError("zoom_in_expected_ratios must contain ratios greater than 1")
        object.__setattr__(self, "zoom_in_expected_ratios", tuple(ratios))
        if len(ratios) < self.far_zoom_taps + self.near_zoom_taps:
            raise ValueError("zoom_in_expected_ratios must cover FAR and NEAR taps")
        if self.rescue_zoom_taps is not None:
            _integer(self.rescue_zoom_taps, "rescue_zoom_taps")
            if not self.far_zoom_taps <= self.rescue_zoom_taps <= len(ratios):
                raise ValueError("rescue_zoom_taps must be between FAR and the innermost known level")
        if _number(self.zoom_in_ratio_tolerance_fraction, "zoom_in_ratio_tolerance_fraction") >= 1:
            raise ValueError("zoom_in_ratio_tolerance_fraction must be less than 1")
        if _number(self.zoom_stability_mad, "zoom_stability_mad", inclusive=True) > 255:
            raise ValueError("zoom_stability_mad must be at most 255")
        if (_number(self.zoom_unstable_mad, "zoom_unstable_mad") > 255
                or self.zoom_unstable_mad < self.zoom_stability_mad):
            raise ValueError("zoom_unstable_mad must be at least zoom_stability_mad and at most 255")
        _number(self.target_identity_radius_px, "target_identity_radius_px")
        _number(self.ramp_min_s, "ramp_min_s")
        if _number(self.dead_reckoning_error_fraction, "dead_reckoning_error_fraction", inclusive=True) > 2:
            raise ValueError("dead_reckoning_error_fraction must be in [0, 2]")
        if _number(self.push_undershoot, "push_undershoot") > 1:
            raise ValueError("push_undershoot must be in (0, 1]")
        _integer(self.card_mask_margin_px, "card_mask_margin_px", minimum=0)
        _integer(self.card_band_confirm_reads, "card_band_confirm_reads")
        _integer(self.zoom_moved_stage1_inliers, "zoom_moved_stage1_inliers")
        if _number(self.zoom_moved_ratio_delta, "zoom_moved_ratio_delta") <= self.zoom_noop_tolerance or \
                self.zoom_moved_ratio_delta >= 1:
            raise ValueError("zoom_moved_ratio_delta must exceed zoom_noop_tolerance and be less than 1")
        if not isinstance(self.scale_hud_masks, (tuple, list)):
            raise ValueError("scale_hud_masks must contain rectangles")
        for name, length in (("scale_roi", 4), ("reticle_mask", 4), ("reticle_center", 2), ("card_mask_band", 4)):
            value = getattr(self, name)
            if not isinstance(value, (tuple, list)) or len(value) != length:
                raise ValueError(f"{name} must contain {length} integers")
            for item in value:
                _integer(item, name, minimum=0)
            if length == 4 and min(value[2:]) <= 0:
                raise ValueError(f"{name} must have positive dimensions")
        object.__setattr__(self, "card_mask_band", tuple(self.card_mask_band))
        for rectangle in self.scale_hud_masks:
            if not isinstance(rectangle, (tuple, list)) or len(rectangle) != 4:
                raise ValueError("scale_hud_masks must contain rectangles")
            for item in rectangle:
                _integer(item, "scale_hud_masks", minimum=0)
            if min(rectangle[2:]) <= 0:
                raise ValueError("scale_hud_masks must have positive dimensions")
        for name in ("zoom_in_command", "zoom_out_command"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty command name")

    def validate_commands(self, commands: CommandRegistry) -> None:
        for name in (self.zoom_in_command, self.zoom_out_command):
            if name not in commands:
                raise ValueError(f"unknown zoom command '{name}'")
            payload = commands.get(name)()
            if set(payload) != {"aim_x", "aim_y", "aim_duration"}:
                raise ValueError(f"zoom command '{name}' must be an aim_duration payload")
            for key in ("aim_x", "aim_y", "aim_duration"):
                _integer(payload[key], key, minimum=-100 if key != "aim_duration" else 1)
                if key != "aim_duration" and payload[key] > 100:
                    raise ValueError(f"{key} exceeds controller range")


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
        prior = {"learned_prior_px_s": data["learned_prior_px_s"]} if "learned_prior_px_s" in data else {}
        return PanSpeed(**{key: data[key] for key in speed_keys}, **prior)
    optional = {"zoom_in_expected_ratios", "zoom_in_ratio_tolerance_fraction", "zoom_stability_mad",
                "zoom_unstable_mad", "card_mask_margin_px", "card_mask_band", "card_band_confirm_reads",
                "zoom_moved_ratio_delta", "zoom_moved_stage1_inliers", "target_identity_radius_px",
                "push_undershoot", "ramp_min_s", "dead_reckoning_error_fraction", "phase_gate",
                "zoom_tap_ratio_expected", "zoom_tap_ratio_tolerance", "rescue_zoom_taps",
                "fine_card_accept_radius_px"}
    keys = tuple(name for name in MapPanConfig.__dataclass_fields__ if name not in ("far", "near") and name not in optional)
    for key in keys:
        if key not in values:
            raise ValueError(f"map pan config missing required key '{key}'")
    return MapPanConfig(far=speed("FAR"), near=speed("NEAR"),
                        **{key: values[key] for key in keys},
                        **{key: values[key] for key in optional if key in values})
