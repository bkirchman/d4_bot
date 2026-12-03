from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from framework.interfaces import StampedFrame

from .cadence import CadencedDetector


@dataclass(frozen=True, slots=True)
class BarFillResult:
    present: bool
    fill_px: int | None
    left: int | None
    right: int | None


class BarFillDetector:
    def __init__(self, roi: tuple[int, int, int, int], config: dict[str, Any]) -> None:
        self.roi = roi
        hue = config.get("hue_range")
        if not isinstance(hue, list) or len(hue) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 179 for value in hue
        ):
            raise ValueError("hue_range must contain two integers in OpenCV's hue range")
        self.hue_range = (hue[0], hue[1])
        self.saturation_min = self._integer(config, "saturation_min", 0, 255)
        self.value_min = self._integer(config, "value_min", 0, 255)
        self.min_fill_px = self._integer(config, "min_fill_px", 1, roi[2])
        cadence = self._integer(config, "cadence", 1)
        fraction = config.get("column_red_fraction")
        if (
            isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0 <= fraction <= 1
        ):
            raise ValueError("column_red_fraction must be finite and between 0 and 1")
        self.column_red_fraction = float(fraction)
        self._cadenced = CadencedDetector(self._measure, cadence)

    @staticmethod
    def _integer(config: dict[str, Any], key: str, minimum: int, maximum: int | None = None) -> int:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (
            maximum is not None and value > maximum
        ):
            raise ValueError(f"{key} must be an integer in the allowed range")
        return value

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def _measure(self, image: Any) -> BarFillResult:
        x, y, width, height = self.roi
        if x < 0 or y < 0 or width <= 0 or height <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
            raise ValueError("bar fill ROI must fit within the frame")
        hsv = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        lo, hi = self.hue_range
        hue_match = (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)
        mask = hue_match & (saturation >= self.saturation_min) & (value >= self.value_min)
        columns = np.flatnonzero(np.mean(mask, axis=0) > self.column_red_fraction)
        if columns.size == 0:
            return BarFillResult(False, None, None, None)
        left, right = int(columns[0]), int(columns[-1])
        fill_px = right - left + 1
        if fill_px < self.min_fill_px:
            return BarFillResult(False, None, None, None)
        return BarFillResult(True, fill_px, left, right)

    def update(self, frame: StampedFrame) -> BarFillResult | None:
        return self._cadenced.update(frame)
