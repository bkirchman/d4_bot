"""Helltide rift icons on the minimap."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class RiftIconSettings:
    """HSV ranges, sizes and pixel counts, all inclusive."""

    leaf_hue_range: tuple[int, int]
    leaf_saturation_range: tuple[int, int]
    leaf_value_range: tuple[int, int]
    leaf_area_range: tuple[int, int]
    box_x_range: tuple[int, int]  # relative to the leaf centre
    box_y_range: tuple[int, int]
    white_saturation_below: int
    white_value_above: int
    orange_hue_range: tuple[int, int]
    orange_saturation_min: int
    orange_value_min: int
    active_white_below: int
    active_orange_min: int


@dataclass(frozen=True, slots=True)
class RiftIcon:
    dx: float  # leaf centre from the minimap centre
    dy: float
    active: bool


def load_rift_icon_settings(config: Any) -> RiftIconSettings:
    if not isinstance(config, dict):
        raise ValueError("rift_icon must be a mapping")
    names = [item.name for item in fields(RiftIconSettings)]
    if set(config) != set(names):
        raise ValueError(f"rift_icon must have exactly the keys {', '.join(names)}")
    values: dict[str, Any] = {}
    for name in names:
        value = config[name]
        pair = name.endswith("_range")
        items = value if pair and isinstance(value, list) else [value]
        if (len(items) != (2 if pair else 1) or any(type(item) is not int for item in items)
                or (pair and items[0] > items[1])):
            raise ValueError(f"rift_icon.{name} must be {'an ordered pair of integers' if pair else 'an integer'}")
        values[name] = tuple(items) if pair else value
    return RiftIconSettings(**values)


def find_rift_icons(
    hsv: np.ndarray, settings: RiftIconSettings, center: tuple[float, float] | None = None,
) -> tuple[RiftIcon, ...]:
    """Rift icons on a minimap HSV crop, found by the leaf beside each."""
    height, width = hsv.shape[:2]
    center = (width / 2, height / 2) if center is None else center
    hue, saturation, value = settings.leaf_hue_range, settings.leaf_saturation_range, settings.leaf_value_range
    leaves = cv2.inRange(hsv, (hue[0], saturation[0], value[0]), (hue[1], saturation[1], value[1]))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(leaves, connectivity=8)
    icons = []
    for index in range(1, count):
        if not settings.leaf_area_range[0] <= stats[index, cv2.CC_STAT_AREA] <= settings.leaf_area_range[1]:
            continue
        x, y = (float(item) for item in centroids[index])
        box = hsv[max(0, round(y) + settings.box_y_range[0]):max(0, round(y) + settings.box_y_range[1] + 1),
                  max(0, round(x) + settings.box_x_range[0]):max(0, round(x) + settings.box_x_range[1] + 1)]
        white = np.count_nonzero((box[:, :, 1] < settings.white_saturation_below)
                                 & (box[:, :, 2] > settings.white_value_above))
        orange = np.count_nonzero(
            (box[:, :, 0] >= settings.orange_hue_range[0]) & (box[:, :, 0] <= settings.orange_hue_range[1])
            & (box[:, :, 1] >= settings.orange_saturation_min) & (box[:, :, 2] >= settings.orange_value_min))
        icons.append(RiftIcon(
            x - center[0], y - center[1],
            bool(white < settings.active_white_below or orange >= settings.active_orange_min)))
    return tuple(icons)


def in_rift_box(dx: float, dy: float, icon: RiftIcon, settings: RiftIconSettings) -> bool:
    """Whether a minimap offset lies on the rift drawn beside the leaf."""
    return (settings.box_x_range[0] <= dx - icon.dx <= settings.box_x_range[1]
            and settings.box_y_range[0] <= dy - icon.dy <= settings.box_y_range[1])
