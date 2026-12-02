from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from framework.interfaces import StampedFrame

from .cadence import CadencedDetector


@dataclass(frozen=True, slots=True)
class SegmentBarResult:
    fractions: tuple[float, ...]
    filled: int
    contiguous: bool
    frame_id: int


class SegmentBarDetector:
    def __init__(self, roi: tuple[int, int, int, int], config: dict[str, Any]) -> None:
        self.roi = roi
        self.segments = self._integer(config, "segments", 1)
        self.inset_px = self._integer(config, "inset_px", 0)
        self.saturation_min = self._integer(config, "saturation_min", 0, 255)
        self.value_min = self._integer(config, "value_min", 0, 255)
        cadence = self._integer(config, "cadence", 1)
        hue = config.get("hue_range")
        if not isinstance(hue, list) or len(hue) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 179 for value in hue
        ):
            raise ValueError("hue_range must contain two integers in OpenCV's hue range")
        self.hue_range = (hue[0], hue[1])
        threshold = config.get("segment_fill_threshold")
        if (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0 <= threshold <= 1
        ):
            raise ValueError("segment_fill_threshold must be finite and between 0 and 1")
        self.segment_fill_threshold = float(threshold)
        if roi[2] // self.segments <= 2 * self.inset_px or roi[3] <= 2 * self.inset_px:
            raise ValueError("inset_px leaves an empty segment")
        self._cadenced = CadencedDetector(self._fractions, cadence)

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

    def _fractions(self, image: Any) -> tuple[float, ...]:
        x, y, width, height = self.roi
        if x < 0 or y < 0 or width <= 0 or height <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
            raise ValueError("segment bar ROI must fit within the frame")
        hsv = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        lo, hi = self.hue_range
        hue_match = (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)
        mask = hue_match & (saturation >= self.saturation_min) & (value >= self.value_min)
        inset = self.inset_px
        return tuple(
            float(np.mean(mask[inset:height - inset, i * width // self.segments + inset:
                               (i + 1) * width // self.segments - inset]))
            for i in range(self.segments)
        )

    def update(self, frame: StampedFrame) -> SegmentBarResult | None:
        fractions = self._cadenced.update(frame)
        if fractions is None:
            return None
        filled_flags = tuple(fraction >= self.segment_fill_threshold for fraction in fractions)
        filled = sum(filled_flags)
        frame_id = self.last_inference_frame_id
        assert frame_id is not None
        return SegmentBarResult(fractions, filled, filled_flags == (True,) * filled + (False,) * (self.segments - filled), frame_id)
