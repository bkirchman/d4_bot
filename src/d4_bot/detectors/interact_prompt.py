from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from framework.interfaces import StampedFrame

from .cadence import CadencedDetector
from .interact_label import InteractLabelDetector
from .reward_dialog import RewardDialogDetector, Roi


@dataclass(frozen=True, slots=True)
class InteractPromptResult:
    present: bool
    score: float
    frame_id: int


class InteractPromptDetector:
    def __init__(self, config: dict[str, Any], rois: dict[str, Roi], root: Path) -> None:
        name = config.get("roi")
        if not isinstance(name, str) or name not in rois:
            raise ValueError("interact prompt roi must reference a known ROI")
        self.roi = RewardDialogDetector._roi(rois[name], "interact prompt roi")
        glyph = config.get("glyph")
        if not isinstance(glyph, dict) or not isinstance(glyph.get("template"), str):
            raise ValueError("interact prompt glyph template must be configured")
        image = cv2.imread(str(root / glyph["template"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("interact prompt glyph template could not be loaded")
        crop = RewardDialogDetector._roi(glyph.get("crop"), "glyph crop")
        if image.shape[:2] != (crop[3], crop[2]):
            raise ValueError("interact prompt glyph dimensions do not match crop")
        self.mask = InteractLabelDetector._green_mask(image)
        if not np.any(self.mask):
            raise ValueError("interact prompt glyph mask is empty")
        self.threshold = RewardDialogDetector._fraction(glyph, "threshold")
        self._cadenced = CadencedDetector(self._measure, RewardDialogDetector._integer(config, "cadence", 1))

    def _measure(self, image: np.ndarray) -> tuple[bool, float]:
        x, y, w, h = self.roi
        if y + h > image.shape[0] or x + w > image.shape[1]:
            raise ValueError("interact prompt ROI must fit in the frame")
        region = InteractLabelDetector._green_mask(image[y:y + h, x:x + w])
        values = 1.0 - cv2.matchTemplate(region, self.mask, cv2.TM_SQDIFF_NORMED)
        _, score, _, _ = cv2.minMaxLoc(values)
        return score >= self.threshold, float(score)

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def update(self, frame: StampedFrame) -> InteractPromptResult | None:
        result = self._cadenced.update(frame)
        if result is None:
            return None
        assert self.last_inference_frame_id is not None
        return InteractPromptResult(*result, self.last_inference_frame_id)
