from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from framework.contrib.detection import TemplateMatchDetector
from framework.interfaces import StampedFrame

from .cadence import CadencedDetector


RewardKind = Literal["starred", "junk", "other"]
Roi = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class RewardDialogResult:
    present: bool
    rows: tuple[RewardKind, ...]
    highlighted_row: int | None
    frame_id: int


@dataclass(frozen=True, slots=True)
class _Layout:
    title_roi: Roi
    title: TemplateMatchDetector
    footer_roi: Roi
    footer: TemplateMatchDetector
    name_rois: tuple[Roi, ...]
    background_rois: tuple[Roi, ...]


class RewardDialogDetector:
    def __init__(self, config: dict[str, Any], rois: dict[str, Roi], root: Path) -> None:
        title_roi, title = self._template(config, "title", rois, root)
        footer_roi, footer = self._template(config, "footer", rois, root)
        layouts = config.get("layouts")
        if not isinstance(layouts, list) or len(layouts) != 2:
            raise ValueError("layouts must contain three- and four-row layouts")
        parsed = []
        for layout in layouts:
            if not isinstance(layout, dict):
                raise ValueError("layouts must contain mappings")
            names = self._row_rois(layout, "name_rois")
            backgrounds = self._row_rois(layout, "background_rois")
            if len(names) != len(backgrounds):
                raise ValueError("layout name_rois and background_rois must have equal lengths")
            matches = []
            for key, base_roi, base_detector in (("title", title_roi, title), ("footer", footer_roi, footer)):
                name = layout.get(f"{key}_roi")
                if not isinstance(name, str) or name not in rois:
                    raise ValueError(f"{key}_roi must reference a known ROI")
                roi = self._roi(rois[name], f"{key}_roi")
                if roi[2:] != base_roi[2:]:
                    raise ValueError(f"{key}_roi must match template search ROI dimensions")
                if roi == base_roi:
                    detector = base_detector
                else:
                    spec = dict(config[key])
                    spec["roi"] = name
                    cx, cy, cw, ch = self._roi(spec["crop"], f"{key} crop")
                    spec["crop"] = [cx + roi[0] - base_roi[0], cy + roi[1] - base_roi[1], cw, ch]
                    _, detector = self._template({key: spec}, key, rois, root)
                matches.append((roi, detector))
            parsed.append(_Layout(*matches[0], *matches[1], names, backgrounds))
        if {len(layout.name_rois) for layout in parsed} != {3, 4}:
            raise ValueError("layouts must contain exactly one three-row and one four-row layout")
        self.layouts = tuple(parsed)
        self.orange_hue_range = self._hue(config, "orange_hue_range")
        self.orange_saturation_min = self._integer(config, "orange_saturation_min", 0, 255)
        self.orange_value_min = self._integer(config, "orange_value_min", 0, 255)
        self.orange_fraction_min = self._fraction(config, "orange_fraction_min")
        self.gray_saturation_max = self._integer(config, "gray_saturation_max", 0, 255)
        self.text_value_min = self._integer(config, "text_value_min", 0, 255)
        self.gray_fraction_min = self._fraction(config, "gray_fraction_min")
        self.gray_text_fraction_min = self._fraction(config, "gray_text_fraction_min")
        self.red_hue_range = self._hue(config, "red_hue_range")
        self.red_saturation_min = self._integer(config, "red_saturation_min", 0, 255)
        self.red_value_min = self._integer(config, "red_value_min", 0, 255)
        self.red_fraction_min = self._fraction(config, "red_fraction_min")
        for key in ("orange_fraction_min", "gray_fraction_min", "gray_text_fraction_min", "red_fraction_min"):
            if getattr(self, key) == 0:
                raise ValueError(f"{key} must be greater than zero")
        self._cadenced = CadencedDetector(self._measure, self._integer(config, "cadence", 1))

    @staticmethod
    def _integer(config: dict[str, Any], key: str, minimum: int, maximum: int | None = None) -> int:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (
            maximum is not None and value > maximum
        ):
            raise ValueError(f"{key} must be an integer in the allowed range")
        return value

    @staticmethod
    def _fraction(config: dict[str, Any], key: str) -> float:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be finite and between 0 and 1")
        return float(value)

    @classmethod
    def _hue(cls, config: dict[str, Any], key: str) -> tuple[int, int]:
        value = config.get(key)
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{key} must contain two hue values")
        return (cls._integer({key: value[0]}, key, 0, 179),
                cls._integer({key: value[1]}, key, 0, 179))

    @staticmethod
    def _roi(value: Any, key: str) -> Roi:
        if not isinstance(value, (list, tuple)) or len(value) != 4 or any(
            isinstance(v, bool) or not isinstance(v, int) for v in value
        ):
            raise ValueError(f"{key} must be [x, y, width, height]")
        x, y, width, height = value
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError(f"{key} must be a positive-area ROI")
        return x, y, width, height

    @classmethod
    def _row_rois(cls, config: dict[str, Any], key: str) -> tuple[Roi, ...]:
        values = config.get(key)
        if not isinstance(values, list) or len(values) not in (3, 4):
            raise ValueError(f"{key} must contain three or four ROIs")
        return tuple(cls._roi(value, key) for value in values)

    @classmethod
    def _template(
        cls, config: dict[str, Any], key: str, rois: dict[str, Roi], root: Path,
    ) -> tuple[Roi, TemplateMatchDetector]:
        spec = config.get(key)
        if not isinstance(spec, dict):
            raise ValueError(f"{key} must be a mapping")
        name, path = spec.get("roi"), spec.get("template")
        if not isinstance(name, str) or name not in rois:
            raise ValueError(f"{key} roi must reference a known ROI")
        if not isinstance(path, str) or not path:
            raise ValueError(f"{key} template must be a path")
        roi = cls._roi(rois[name], f"{key} roi")
        crop = cls._roi(spec.get("crop"), f"{key} crop")
        x, y, width, height = roi
        cx, cy, cw, ch = crop
        if cx < x or cy < y or cx + cw > x + width or cy + ch > y + height:
            raise ValueError(f"{key} crop must fit in its ROI")
        template = cv2.imread(str(root / path), cv2.IMREAD_COLOR)
        if template is None or template.shape[:2] != (ch, cw):
            raise ValueError(f"{key} template could not be loaded or has incorrect dimensions: {path}")
        return roi, TemplateMatchDetector(template, (x, y, x + width, y + height), cls._fraction(spec, "threshold"))

    @staticmethod
    def _crop(image: Any, roi: Roi) -> Any:
        x, y, width, height = roi
        if y + height > image.shape[0] or x + width > image.shape[1]:
            raise ValueError("reward dialog ROI must fit within the frame")
        return image[y:y + height, x:x + width]

    @staticmethod
    def _hue_mask(hue: Any, bounds: tuple[int, int]) -> Any:
        lo, hi = bounds
        return (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)

    def _red_mask(self, hsv: Any) -> Any:
        hue, saturation, value = cv2.split(hsv)
        return (self._hue_mask(hue, self.red_hue_range) & (saturation >= self.red_saturation_min)
                & (value >= self.red_value_min))

    def _classify(self, image: Any, roi: Roi) -> RewardKind:
        hsv = cv2.cvtColor(self._crop(image, roi), cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        orange = (self._hue_mask(hue, self.orange_hue_range) & (saturation >= self.orange_saturation_min)
                  & (value >= self.orange_value_min))
        if float(np.mean(orange)) >= self.orange_fraction_min:
            return "starred"
        gray = (saturation <= self.gray_saturation_max) & (value >= self.text_value_min)
        text = (value >= self.text_value_min) & ~self._red_mask(hsv)
        if (float(np.mean(gray)) >= self.gray_fraction_min and np.any(text)
                and np.count_nonzero(gray) / np.count_nonzero(text) >= self.gray_text_fraction_min):
            return "junk"
        return "other"

    def _measure(self, image: Any) -> tuple[bool, tuple[RewardKind, ...], int | None]:
        for layout in self.layouts:
            for roi in (layout.title_roi, layout.footer_roi, *layout.name_rois, *layout.background_rois):
                self._crop(image, roi)
            if layout.title(image) and layout.footer(image):
                rows = tuple(self._classify(image, roi) for roi in layout.name_rois)
                red_fractions = tuple(
                    float(np.mean(self._red_mask(cv2.cvtColor(self._crop(image, roi), cv2.COLOR_BGR2HSV))))
                    for roi in layout.background_rois
                )
                index = int(np.argmax(red_fractions))
                highlighted = index if red_fractions[index] >= self.red_fraction_min else None
                return True, rows, highlighted
        return False, (), None

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def update(self, frame: StampedFrame) -> RewardDialogResult | None:
        measurement = self._cadenced.update(frame)
        if measurement is None:
            return None
        frame_id = self.last_inference_frame_id
        assert frame_id is not None
        return RewardDialogResult(*measurement, frame_id)
