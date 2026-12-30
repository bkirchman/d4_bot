from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from framework.interfaces import StampedFrame

from .rift_icon import RiftIconSettings, find_rift_icons, in_rift_box, load_rift_icon_settings

_ROOT = Path(__file__).resolve().parents[3]  # template paths in the config are relative to this


@dataclass(frozen=True, slots=True)
class DotBlob:
    dx: float
    dy: float
    area: int
    est_count: int
    band: str


@dataclass(frozen=True, slots=True)
class ClusterBearing:
    dx: float
    dy: float
    distance: float
    est_count: int


@dataclass(frozen=True, slots=True)
class BandSummary:
    dots_total: int
    est_in_radius: int
    nearest_cluster: ClusterBearing | None


@dataclass(frozen=True, slots=True)
class _LootIcon:
    min_area: int
    max_area: int
    mean_hue_min: float
    fragment_radius_px: int


@dataclass(frozen=True, slots=True)
class _IgnoreIcon:
    """A map icon drawn in a band's colour; blobs on it are not enemies."""

    template: np.ndarray
    threshold: float
    half_threshold: float
    border_px: int  # a half only counts this close to the edge that cuts it off
    box: tuple[int, int]  # reach across and down from the icon centre

    def centres(self, image: np.ndarray) -> np.ndarray:
        """(x, y) of every place the icon, or its visible half at an edge, matches."""
        height, width = self.template.shape[:2]
        half_w, half_h = width - width // 2, height - height // 2
        reach_w, reach_h = half_w + self.border_px, half_h + self.border_px
        rows, columns = image.shape[:2]
        # (image strip, its origin, part of the template, part's offset within the template)
        searches = (
            (image, (0, 0), self.template, (0, 0), self.threshold),
            (image[:, :reach_w], (0, 0), self.template[:, -half_w:], (width - half_w, 0), self.half_threshold),
            (image[:, -reach_w:], (columns - reach_w, 0), self.template[:, :half_w], (0, 0), self.half_threshold),
            (image[:reach_h], (0, 0), self.template[-half_h:], (0, height - half_h), self.half_threshold),
            (image[-reach_h:], (0, rows - reach_h), self.template[:half_h], (0, 0), self.half_threshold),
        )
        found = []
        for strip, origin, part, offset, threshold in searches:
            scores = cv2.matchTemplate(strip, part, cv2.TM_CCOEFF_NORMED)
            y, x = np.nonzero(np.isfinite(scores) & (scores >= threshold))
            found.append(np.stack((x + origin[0] - offset[0] + width / 2,
                                   y + origin[1] - offset[1] + height / 2), axis=1))
        return np.concatenate(found)


@dataclass(frozen=True, slots=True)
class _Band:
    name: str
    hue_range: tuple[int, int]
    saturation_min: int
    value_min: int
    icon_min_area: int | None = None
    mean_value_min: int | None = None
    loot_icon: _LootIcon | None = None
    ignore_icons: tuple[_IgnoreIcon, ...] = ()
    rift_icon: RiftIconSettings | None = None


@dataclass(frozen=True, slots=True)
class MinimapEnemyDotsResult:
    dots_total: int
    dots_in_radius: int
    present: bool
    diagnostic_counts: dict[int, int]
    dots: tuple[DotBlob, ...] = ()
    est_in_radius: int = 0
    nearest_cluster: ClusterBearing | None = None
    by_band: dict[str, BandSummary] = field(default_factory=dict)
    bearing_radius_px: int | None = None
    icons_ignored: int = 0
    loot_ignored: int = 0
    rift_ignored: int = 0


class MinimapEnemyDotsDetector:
    def __init__(self, roi: tuple[int, int, int, int], config: dict[str, Any]) -> None:
        self.roi = roi
        bands = config.get("bands")
        if not isinstance(bands, list) or not bands:
            raise ValueError("bands must be a non-empty list")
        self.min_area = self._integer(config, "min_area", 1)
        self.max_area = self._integer(config, "max_area", self.min_area)
        self.bands: list[_Band] = []
        names: set[str] = set()
        for band in bands:
            if not isinstance(band, dict):
                raise ValueError("bands must contain mappings")
            name = band.get("name")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("band names must be non-empty and unique")
            names.add(name)
            hue = self._integer_list(band, "hue_range", 2)
            if any(not 0 <= value <= 179 for value in hue):
                raise ValueError("hue_range must be within OpenCV's hue range")
            self.bands.append(_Band(
                name=name,
                hue_range=(hue[0], hue[1]),
                saturation_min=self._integer(band, "saturation_min", 0, 255),
                value_min=self._integer(band, "value_min", 0, 255),
                icon_min_area=(
                    self._integer(band, "icon_min_area", self.min_area + 1, self.max_area)
                    if band.get("icon_min_area") is not None else None
                ),
                mean_value_min=(
                    self._integer(band, "mean_value_min", 0, 255)
                    if band.get("mean_value_min") is not None else None
                ),
                loot_icon=self._loot_icon(band["loot_icon"]) if band.get("loot_icon") is not None else None,
                ignore_icons=self._ignore_icons(band.get("ignore_icons")),
                rift_icon=(load_rift_icon_settings(band["rift_icon"])
                           if band.get("rift_icon") is not None else None),
            ))
        engage_bands = config.get("engage_bands")
        if (
            not isinstance(engage_bands, list)
            or not engage_bands
            or any(not isinstance(name, str) or name not in names for name in engage_bands)
        ):
            raise ValueError("engage_bands must be a non-empty list of band names")
        self.engage_bands = frozenset(engage_bands)
        self.single_dot_area = self._integer(config, "single_dot_area", 1)
        self.bearing_radius_px = self._integer(config, "bearing_radius_px", 1)
        self.cluster_radius_px = self._integer(config, "cluster_radius_px", 1, self.bearing_radius_px)
        self.radius_px = self._integer(config, "radius_px", 1)
        self.min_dots = self._integer(config, "min_dots", 1)
        self.cadence = self._integer(config, "cadence", 1)
        self.diagnostic_radii = self._integer_list(config, "diagnostic_radii")
        if not self.diagnostic_radii or any(radius <= 0 for radius in self.diagnostic_radii):
            raise ValueError("diagnostic_radii must contain positive integers")
        if len(set(self.diagnostic_radii)) != len(self.diagnostic_radii):
            raise ValueError("diagnostic_radii must not contain duplicates")
        if "center_offset" not in config:
            raise ValueError("missing required key 'center_offset'")
        center = config["center_offset"]
        if center is None:
            self.center = (roi[2] / 2, roi[3] / 2)
        else:
            self.center = tuple(self._integer_list(config, "center_offset", 2))
            if not (0 <= self.center[0] < roi[2] and 0 <= self.center[1] < roi[3]):
                raise ValueError("center_offset must lie within the ROI")
        self.last_inference_frame_id: int | None = None

    def _loot_icon(self, config: Any) -> _LootIcon:
        if not isinstance(config, dict):
            raise ValueError("loot_icon must be a mapping")
        min_area = self._integer(config, "min_area", self.min_area)
        hue = config.get("mean_hue_min")
        if isinstance(hue, bool) or not isinstance(hue, (int, float)) or not 0 <= hue <= 179:
            raise ValueError("mean_hue_min must be a number within OpenCV's hue range")
        return _LootIcon(
            min_area=min_area,
            max_area=self._integer(config, "max_area", min_area),
            mean_hue_min=hue,
            fragment_radius_px=self._integer(config, "fragment_radius_px", 1),
        )

    def _ignore_icons(self, config: Any) -> tuple[_IgnoreIcon, ...]:
        if config is None:
            return ()
        if not isinstance(config, list) or not all(isinstance(item, dict) for item in config):
            raise ValueError("ignore_icons must be a list of mappings")
        icons = []
        for item in config:
            path = item.get("template")
            template = cv2.imread(str(_ROOT / path), cv2.IMREAD_COLOR) if isinstance(path, str) else None
            if template is None:
                raise ValueError(f"ignore_icons template could not be loaded: {path}")
            thresholds = [item.get(key) for key in ("threshold", "half_threshold")]
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1
                   for value in thresholds):
                raise ValueError("ignore_icons thresholds must be numbers in (0, 1]")
            box = self._integer_list(item, "box", 2)
            icons.append(_IgnoreIcon(template, *thresholds, self._integer(item, "border_px", 0),
                                     (box[0], box[1])))
        return tuple(icons)

    @staticmethod
    def _loot_anchors(loot: _LootIcon, hue: Any, labels: Any, stats: Any) -> set[int]:
        anchors = set()
        for index in range(1, len(stats)):
            if not loot.min_area <= stats[index, cv2.CC_STAT_AREA] <= loot.max_area:
                continue
            left, top, w, h = stats[index, :4]
            component = labels[top:top + h, left:left + w] == index
            if hue[top:top + h, left:left + w][component].mean() >= loot.mean_hue_min:
                anchors.add(index)
        return anchors

    @staticmethod
    def _integer(config: dict[str, Any], key: str, minimum: int, maximum: int | None = None) -> int:
        if key not in config:
            raise ValueError(f"missing required key '{key}'")
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (
            maximum is not None and value > maximum
        ):
            raise ValueError(f"{key} must be an integer in the allowed range")
        return value

    @staticmethod
    def _integer_list(config: dict[str, Any], key: str, length: int | None = None) -> list[int]:
        if key not in config:
            raise ValueError(f"missing required key '{key}'")
        value = config[key]
        if not isinstance(value, list) or (length is not None and len(value) != length) or any(
            isinstance(item, bool) or not isinstance(item, int) for item in value
        ):
            raise ValueError(f"{key} must be a list of integers")
        return value

    def detect(self, image: Any) -> MinimapEnemyDotsResult:
        x, y, width, height = self.roi
        if x < 0 or y < 0 or width <= 0 or height <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
            raise ValueError("minimap ROI must fit within the frame")
        crop = image[y:y + height, x:x + width]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        blobs: list[DotBlob] = []
        by_band: dict[str, BandSummary] = {}
        icons_ignored = 0
        loot_ignored = 0
        rift_ignored = 0
        for band in self.bands:
            lo, hi = band.hue_range
            ranges = ((lo, hi),) if lo <= hi else ((lo, 179), (0, hi))
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                mask |= cv2.inRange(
                    hsv,
                    np.array((lower, band.saturation_min, band.value_min), dtype=np.uint8),
                    np.array((upper, 255, 255), dtype=np.uint8),
                )
            count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            band_blobs: list[DotBlob] = []
            anchors = (self._loot_anchors(band.loot_icon, hsv[:, :, 0], labels, stats)
                       if band.loot_icon is not None else set())
            icons: list[tuple[np.ndarray, tuple[int, int]]] | None = None
            rifts = None
            for index in range(1, count):
                area = int(stats[index, cv2.CC_STAT_AREA])
                if anchors and (index in anchors or any(
                        math.dist(centroids[index], centroids[anchor]) <= band.loot_icon.fragment_radius_px
                        for anchor in anchors)):
                    # Specks below min_area were never candidates, so they are not counted.
                    loot_ignored += area >= self.min_area
                    continue
                if self.min_area <= area <= self.max_area:
                    if band.icon_min_area is not None and area >= band.icon_min_area:
                        icons_ignored += 1
                        continue
                    if band.mean_value_min is not None:
                        left, top, w, h = stats[index, :4]
                        component = labels[top:top + h, left:left + w] == index
                        mean_value = hsv[top:top + h, left:left + w, 2][component].mean()
                        if mean_value < band.mean_value_min:
                            continue
                    cx, cy = (float(value) for value in centroids[index])
                    dx, dy = cx - self.center[0], cy - self.center[1]
                    if band.ignore_icons:
                        # Matched only once the band has a blob to test.
                        if icons is None:
                            icons = [(icon.centres(crop), icon.box) for icon in band.ignore_icons]
                        if any(np.any((np.abs(found[:, 0] - cx) <= across) & (np.abs(found[:, 1] - cy) <= down))
                               for found, (across, down) in icons):
                            icons_ignored += 1
                            continue
                    if band.rift_icon is not None:
                        if rifts is None:
                            rifts = [rift for rift in find_rift_icons(hsv, band.rift_icon, self.center)
                                     if rift.active]
                        if any(in_rift_box(dx, dy, rift, band.rift_icon) for rift in rifts):
                            rift_ignored += 1
                            continue
                    band_blobs.append(DotBlob(
                        dx=dx,
                        dy=dy,
                        area=area,
                        est_count=max(1, round(area / self.single_dot_area)),
                        band=band.name,
                    ))
            band_blobs.sort(key=lambda dot: dot.dx ** 2 + dot.dy ** 2)
            by_band[band.name] = self._summarize(band_blobs)
            if band.name in self.engage_bands:
                blobs.extend(band_blobs)
        blobs.sort(key=lambda dot: dot.dx ** 2 + dot.dy ** 2)
        return MinimapEnemyDotsResult(
            **self._totals(tuple(blobs)),
            by_band=by_band,
            bearing_radius_px=self.bearing_radius_px,
            icons_ignored=icons_ignored,
            loot_ignored=int(loot_ignored),
            rift_ignored=rift_ignored,
        )

    def _summarize(self, dots: list[DotBlob]) -> BandSummary:
        distances = [dot.dx ** 2 + dot.dy ** 2 for dot in dots]
        est_in_radius = sum(
            dot.est_count for dot, distance in zip(dots, distances)
            if distance <= self.radius_px ** 2
        )
        nearest_cluster = None
        if dots and distances[0] <= self.bearing_radius_px ** 2:
            nearest = dots[0]
            cluster = [
                dot for dot in dots
                if (dot.dx - nearest.dx) ** 2 + (dot.dy - nearest.dy) ** 2 <= self.cluster_radius_px ** 2
            ]
            est_count = sum(dot.est_count for dot in cluster)
            dx = sum(dot.dx * dot.est_count for dot in cluster) / est_count
            dy = sum(dot.dy * dot.est_count for dot in cluster) / est_count
            nearest_cluster = ClusterBearing(dx=dx, dy=dy, distance=math.hypot(dx, dy), est_count=est_count)
        return BandSummary(
            dots_total=len(dots),
            est_in_radius=est_in_radius,
            nearest_cluster=nearest_cluster,
        )

    def without(self, result: MinimapEnemyDotsResult,
                drop: Callable[[DotBlob], bool]) -> MinimapEnemyDotsResult:
        """The result as if the dots drop() names had not been seen."""
        dots = tuple(dot for dot in result.dots if not drop(dot))
        if len(dots) == len(result.dots):
            return result
        by_band = dict(result.by_band)
        for name in self.engage_bands:
            by_band[name] = self._summarize([dot for dot in dots if dot.band == name])
        return replace(result, by_band=by_band, **self._totals(dots))

    def _totals(self, dots: tuple[DotBlob, ...]) -> dict[str, Any]:
        distances = [dot.dx ** 2 + dot.dy ** 2 for dot in dots]
        summary = self._summarize(list(dots))
        return dict(
            dots_total=len(distances),
            dots_in_radius=sum(distance <= self.radius_px ** 2 for distance in distances),
            present=summary.est_in_radius >= self.min_dots,
            diagnostic_counts={
                radius: sum(distance <= radius ** 2 for distance in distances)
                for radius in self.diagnostic_radii
            },
            dots=dots,
            est_in_radius=summary.est_in_radius,
            nearest_cluster=summary.nearest_cluster,
        )

    def update(self, frame: StampedFrame) -> MinimapEnemyDotsResult | None:
        if frame.frame_id % self.cadence:
            return None
        result = self.detect(frame.frame)
        self.last_inference_frame_id = frame.frame_id
        return result
