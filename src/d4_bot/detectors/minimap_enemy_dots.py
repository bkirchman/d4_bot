from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from framework.interfaces import StampedFrame


@dataclass(frozen=True, slots=True)
class DotBlob:
    dx: float
    dy: float
    area: int
    est_count: int


@dataclass(frozen=True, slots=True)
class ClusterBearing:
    dx: float
    dy: float
    distance: float
    est_count: int


@dataclass(frozen=True, slots=True)
class MinimapEnemyDotsResult:
    dots_total: int
    dots_in_radius: int
    present: bool
    diagnostic_counts: dict[int, int]
    dots: tuple[DotBlob, ...] = ()
    est_in_radius: int = 0
    nearest_cluster: ClusterBearing | None = None


class MinimapEnemyDotsDetector:
    def __init__(self, roi: tuple[int, int, int, int], config: dict[str, Any]) -> None:
        self.roi = roi
        self.hue_range = self._integer_list(config, "hue_range", 2)
        if not 0 <= self.hue_range[0] <= self.hue_range[1] <= 179:
            raise ValueError("hue_range must be ordered within OpenCV's hue range")
        self.saturation_min = self._integer(config, "saturation_min", 0, 255)
        self.value_min = self._integer(config, "value_min", 0, 255)
        self.min_area = self._integer(config, "min_area", 1)
        self.max_area = self._integer(config, "max_area", self.min_area)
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
        hsv = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array((self.hue_range[0], self.saturation_min, self.value_min), dtype=np.uint8),
            np.array((self.hue_range[1], 255, 255), dtype=np.uint8),
        )
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: list[DotBlob] = []
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if self.min_area <= area <= self.max_area:
                blobs.append(DotBlob(
                    dx=float(centroids[index][0] - self.center[0]),
                    dy=float(centroids[index][1] - self.center[1]),
                    area=area,
                    est_count=max(1, round(area / self.single_dot_area)),
                ))
        blobs.sort(key=lambda dot: dot.dx ** 2 + dot.dy ** 2)
        dots = tuple(blobs)
        distances = [dot.dx ** 2 + dot.dy ** 2 for dot in dots]
        nearby = sum(distance <= self.radius_px ** 2 for distance in distances)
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
        return MinimapEnemyDotsResult(
            dots_total=len(distances),
            dots_in_radius=nearby,
            present=est_in_radius >= self.min_dots,
            diagnostic_counts={
                radius: sum(distance <= radius ** 2 for distance in distances)
                for radius in self.diagnostic_radii
            },
            dots=dots,
            est_in_radius=est_in_radius,
            nearest_cluster=nearest_cluster,
        )

    def update(self, frame: StampedFrame) -> MinimapEnemyDotsResult | None:
        if frame.frame_id % self.cadence:
            return None
        result = self.detect(frame.frame)
        self.last_inference_frame_id = frame.frame_id
        return result
