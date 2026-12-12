from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from dataclasses import dataclass

import cv2
import numpy as np

from framework.interfaces import StampedFrame


@dataclass(frozen=True, slots=True)
class MinimapCrowResult:
    dx: float
    dy: float
    score: float
    frame_id: int


class MinimapCrowDetector:
    def __init__(self, roi: tuple[int, int, int, int], config: dict[str, Any], root: Path) -> None:
        self.roi = roi
        image = cv2.imread(str(root / config["template"]), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError("minimap_crow template must be an RGBA image")
        self.template = image[:, :, :3]
        self.mask = image[:, :, 3]
        if not np.any(self.mask):
            raise ValueError("minimap_crow template mask is empty")
        center = config.get("center")
        arrival = config.get("arrival_offset")
        for key, value in (("center", center), ("arrival_offset", arrival)):
            if (not isinstance(value, list) or len(value) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value
            )):
                raise ValueError(f"minimap_crow {key} must contain two finite numbers")
        self.center = tuple(center)
        self.arrival = tuple(arrival)
        for key in ("first_gate_px", "track_gate_px", "threshold"):
            value = config.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0 or (key == "threshold" and value > 1)):
                raise ValueError(f"invalid minimap_crow {key}")
        self.first_gate = config["first_gate_px"]
        self.track_gate = config["track_gate_px"]
        self.threshold = config["threshold"]
        self.reset()

    def reset(self) -> None:
        self._position: tuple[float, float] | None = None

    @staticmethod
    def _subpixel(a: float, b: float, c: float) -> float:
        denominator = a - 2 * b + c
        return float(np.clip(0.5 * (a - c) / denominator, -0.5, 0.5)) if abs(denominator) > 1e-8 else 0.0

    def update(self, frame: StampedFrame) -> MinimapCrowResult | None:
        x, y, w, h = self.roi
        image = frame.frame
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError("minimap_crow ROI must fit within the frame")
        height, width = self.template.shape[:2]
        if w < width or h < height:
            raise ValueError("minimap_crow ROI is smaller than the template")
        scores = cv2.matchTemplate(image[y:y + h, x:x + w], self.template, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
        expected = self._position if self._position is not None else self.arrival
        gate = self.track_gate if self._position is not None else self.first_gate
        yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
        expected_x = self.center[0] + expected[0] - x - width // 2
        expected_y = self.center[1] + expected[1] - y - height // 2
        valid = (xx - expected_x) ** 2 + (yy - expected_y) ** 2 <= gate ** 2
        gated = np.where(valid, scores, -1.0)
        py, px = np.unravel_index(int(np.argmax(gated)), gated.shape)
        score = float(gated[py, px])
        if score < self.threshold:
            return None
        sx = self._subpixel(*scores[py, px - 1:px + 2]) if 0 < px < scores.shape[1] - 1 else 0.0
        sy = self._subpixel(*scores[py - 1:py + 2, px]) if 0 < py < scores.shape[0] - 1 else 0.0
        self._position = (x + px + width // 2 + sx - self.center[0],
                          y + py + height // 2 + sy - self.center[1])
        return MinimapCrowResult(*self._position, score, frame.frame_id)
