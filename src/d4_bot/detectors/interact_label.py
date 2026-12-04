from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from framework.interfaces import StampedFrame

from .cadence import CadencedDetector
from .reward_dialog import RewardDialogDetector, Roi


@dataclass(frozen=True, slots=True)
class InteractLabelResult:
    present: bool
    x: int | None
    y: int | None
    score: float
    frame_id: int


class InteractLabelDetector:
    def __init__(self, config: dict[str, Any], rois: dict[str, Roi], root: Path) -> None:
        roi_name = config.get("roi")
        if not isinstance(roi_name, str) or roi_name not in rois:
            raise ValueError("roi must reference a known ROI")
        self.roi = RewardDialogDetector._roi(rois[roi_name], "roi")
        self.title, self.title_threshold = self._template(config, "title", root)
        self.prompt, self.prompt_threshold = self._template(config, "prompt", root)
        self.offset = self._pair(config, "prompt_offset", nonnegative=False)
        self.tolerance = self._pair(config, "offset_tolerance", nonnegative=True)
        if self.tolerance[0] >= self.roi[2] or self.tolerance[1] >= self.roi[3]:
            raise ValueError("offset_tolerance must fit within roi")
        title_crop = config["title"]["crop"]
        prompt_crop = config["prompt"]["crop"]
        if any(abs(prompt_crop[i] - title_crop[i] - self.offset[i]) > self.tolerance[i] for i in (0, 1)):
            raise ValueError("prompt_offset and offset_tolerance must include the template crop positions")
        self._cadenced = CadencedDetector(
            self._measure, RewardDialogDetector._integer(config, "cadence", 1),
        )

    @staticmethod
    def _pair(config: dict[str, Any], key: str, *, nonnegative: bool) -> tuple[int, int]:
        value = config.get(key)
        if not isinstance(value, list) or len(value) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int) or (nonnegative and v < 0) for v in value
        ):
            raise ValueError(f"{key} must contain two valid integers")
        return value[0], value[1]

    def _template(self, config: dict[str, Any], key: str, root: Path) -> tuple[Any, float]:
        spec = config.get(key)
        if not isinstance(spec, dict):
            raise ValueError(f"{key} must be a mapping")
        path = spec.get("template")
        if not isinstance(path, str) or not path:
            raise ValueError(f"{key} template must be a path")
        x, y, w, h = RewardDialogDetector._roi(spec.get("crop"), f"{key} crop")
        rx, ry, rw, rh = self.roi
        if x < rx or y < ry or x + w > rx + rw or y + h > ry + rh:
            raise ValueError(f"{key} crop must fit in roi")
        template = cv2.imread(str(root / path), cv2.IMREAD_COLOR)
        if template is None or template.shape[:2] != (h, w):
            raise ValueError(f"{key} template could not be loaded or has incorrect dimensions: {path}")
        return template, RewardDialogDetector._fraction(spec, "threshold")

    def _measure(self, image: Any) -> tuple[bool, int | None, int | None, float]:
        x, y, width, height = self.roi
        if y + height > image.shape[0] or x + width > image.shape[1]:
            raise ValueError("interact label ROI must fit within the frame")
        region = image[y:y + height, x:x + width]
        titles = cv2.matchTemplate(region, self.title, cv2.TM_CCOEFF_NORMED)
        prompts = cv2.matchTemplate(region, self.prompt, cv2.TM_CCOEFF_NORMED)
        _, _, _, best_title = cv2.minMaxLoc(titles)
        candidates = np.argwhere(titles >= self.title_threshold)
        if not len(candidates):
            candidates = np.array([[best_title[1], best_title[0]]])
        best_score = 0.0
        best_position: tuple[int, int, float] | None = None
        for ty, tx in candidates:
            px, py = int(tx) + self.offset[0], int(ty) + self.offset[1]
            left = max(0, px - self.tolerance[0])
            top = max(0, py - self.tolerance[1])
            right = min(prompts.shape[1], px + self.tolerance[0] + 1)
            bottom = min(prompts.shape[0], py + self.tolerance[1] + 1)
            if left >= right or top >= bottom:
                continue
            prompt_score = float(np.max(prompts[top:bottom, left:right]))
            title_score = float(titles[ty, tx])
            score = min(title_score, prompt_score)
            if score > best_score:
                best_score = score
            if title_score >= self.title_threshold and prompt_score >= self.prompt_threshold:
                if best_position is None or score >= best_position[2]:
                    best_position = (int(tx), int(ty), score)
        if best_position is None:
            return False, None, None, best_score
        return True, x + best_position[0], y + best_position[1], best_position[2]

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def update(self, frame: StampedFrame) -> InteractLabelResult | None:
        measurement = self._cadenced.update(frame)
        if measurement is None:
            return None
        frame_id = self.last_inference_frame_id
        assert frame_id is not None
        return InteractLabelResult(*measurement, frame_id)
