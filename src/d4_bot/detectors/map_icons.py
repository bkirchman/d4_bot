from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from framework.interfaces import StampedFrame

from .cadence import CadencedDetector
from .phase_gate import PhaseGate
from .reward_dialog import RewardDialogDetector, Roi


IconKind = Literal["waypoint", "city", "whisper_fight"]
IconState = Literal["plain", "selected"]


@dataclass(frozen=True, slots=True)
class Candidate:
    kind: IconKind
    state: IconState
    cx: int
    cy: int
    score: float
    occluded: bool


@dataclass(frozen=True, slots=True)
class MapIconsResult:
    candidates: tuple[Candidate, ...]
    frame_id: int


@dataclass(frozen=True, slots=True)
class _Icon:
    kind: IconKind
    state: IconState
    pixels: np.ndarray
    mask: np.ndarray
    threshold: float


class MapIconsDetector:
    def __init__(
        self, config: dict[str, Any], rois: dict[str, Roi], root: Path, *, gate: PhaseGate | None = None,
    ) -> None:
        self.frame_size = self._pair(config, "frame_size")
        self.center = self._pair(config, "reticle_center")
        if not (0 <= self.center[0] < self.frame_size[0] and 0 <= self.center[1] < self.frame_size[1]):
            raise ValueError("reticle_center must fit in frame_size")
        self.maximum = RewardDialogDetector._integer(config, "max_candidates", 1)
        names = config.get("hud_rois")
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or n not in rois for n in names):
            raise ValueError("hud_rois must reference known ROIs")
        self.hud = tuple(RewardDialogDetector._roi(rois[name], name) for name in names)
        if any(x + w > self.frame_size[0] or y + h > self.frame_size[1] for x, y, w, h in self.hud):
            raise ValueError("hud_rois must fit in frame_size")
        self.icons = tuple(
            self._icon(config, kind, state, root, self.frame_size)
            for kind in ("waypoint", "city", "whisper_fight")
            for state in ("plain", "selected")
        )
        cyan = config.get("cyan")
        if not isinstance(cyan, dict):
            raise ValueError("cyan must be a mapping")
        self.hue = RewardDialogDetector._hue(cyan, "hue_range")
        if self.hue[0] > self.hue[1]:
            raise ValueError("cyan hue_range must not wrap")
        self.saturation = RewardDialogDetector._integer(cyan, "saturation_min", 0, 255)
        self.value = RewardDialogDetector._integer(cyan, "value_min", 0, 255)
        self.min_area = RewardDialogDetector._integer(cyan, "min_area", 1)
        self.fight_proposal = RewardDialogDetector._fraction(config["whisper_fight"], "proposal_threshold")
        self.merge_distance = RewardDialogDetector._integer(config, "merge_distance", 1)
        self._cadenced = CadencedDetector(self._measure, RewardDialogDetector._integer(config, "cadence", 1), gate)

    @staticmethod
    def _pair(config: dict[str, Any], key: str) -> tuple[int, int]:
        value = config.get(key)
        if not isinstance(value, list) or len(value) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in value
        ):
            raise ValueError(f"{key} must contain two non-negative integers")
        return value[0], value[1]

    @staticmethod
    def _icon(
        config: dict[str, Any], kind: IconKind, state: IconState, root: Path, frame_size: tuple[int, int],
    ) -> _Icon:
        group = config.get(kind)
        spec = group.get(state) if isinstance(group, dict) else None
        if not isinstance(spec, dict):
            raise ValueError(f"{kind}.{state} must be a mapping")
        path = spec.get("template")
        if not isinstance(path, str) or not path:
            raise ValueError(f"{kind}.{state} template must be a path")
        x, y, w, h = RewardDialogDetector._roi(spec.get("crop"), f"{kind}.{state} crop")
        if x + w > frame_size[0] or y + h > frame_size[1]:
            raise ValueError(f"{kind}.{state} crop must fit in frame_size")
        template = cv2.imread(str(root / path), cv2.IMREAD_UNCHANGED)
        if template is None or template.shape != (h, w, 4) or not np.any(template[:, :, 3]):
            raise ValueError(f"{kind}.{state} template could not be loaded or has incorrect dimensions: {path}")
        return _Icon(kind, state, template[:, :, :3], template[:, :, 3],
                     RewardDialogDetector._fraction(spec, "threshold"))

    @staticmethod
    def _inside(cx: int, cy: int, roi: Roi) -> bool:
        x, y, w, h = roi
        return x <= cx < x + w and y <= cy < y + h

    def _measure(self, image: np.ndarray) -> tuple[Candidate, ...]:
        if not isinstance(image, np.ndarray) or image.shape != (self.frame_size[1], self.frame_size[0], 3):
            raise ValueError("map icons frame must match configured frame_size and have three channels")
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(hsv, (self.hue[0], self.saturation, self.value),
                           (self.hue[1], 255, 255))
        merged = cv2.dilate(cyan, np.ones((3, 3), dtype=np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        proposals: list[Candidate] = []
        for x, y, width, height, area in stats[1:]:
            if area < self.min_area or width > 150 or height > 150:
                continue
            left, top = max(0, int(x) - 25), max(0, int(y) - 25)
            right = min(image.shape[1], int(x + width) + 25)
            bottom = min(image.shape[0], int(y + height) + 25)
            region = image[top:bottom, left:right]
            for icon in self.icons:
                if icon.kind == "whisper_fight":
                    continue
                h, w = icon.mask.shape
                if region.shape[0] < h or region.shape[1] < w:
                    continue
                matrix = cv2.matchTemplate(region, icon.pixels, cv2.TM_CCOEFF_NORMED, mask=icon.mask)
                matrix = np.nan_to_num(matrix, nan=-1.0, posinf=-1.0, neginf=-1.0)
                maxima = cv2.dilate(matrix, np.ones((7, 7), dtype=np.uint8))
                for dy, dx in np.argwhere((matrix >= icon.threshold) & (matrix == maxima)):
                    cx, cy = left + int(dx) + w // 2, top + int(dy) + h // 2
                    if not (x - 5 <= cx < x + width + 5 and y - 5 <= cy < y + height + 5):
                        continue
                    proposals.append(Candidate(icon.kind, icon.state, cx, cy, min(1.0, float(matrix[dy, dx])),
                                               any(self._inside(cx, cy, roi) for roi in self.hud)))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for icon in self.icons:
            if icon.kind != "whisper_fight":
                continue
            template = cv2.cvtColor(icon.pixels, cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            maxima = cv2.dilate(scores, np.ones((7, 7), dtype=np.uint8))
            h, w = icon.mask.shape
            for y, x in np.argwhere((scores >= self.fight_proposal) & (scores == maxima)):
                patch = image[y:y + h, x:x + w]
                score = float(cv2.matchTemplate(patch, icon.pixels, cv2.TM_CCOEFF_NORMED, mask=icon.mask)[0, 0])
                if np.isfinite(score) and score >= icon.threshold:
                    cx, cy = int(x) + w // 2, int(y) + h // 2
                    proposals.append(Candidate(icon.kind, icon.state, cx, cy, min(1.0, score),
                                               any(self._inside(cx, cy, roi) for roi in self.hud)))
        proposals.sort(key=lambda c: -c.score)
        candidates: list[Candidate] = []
        for candidate in proposals:
            if not any((candidate.cx - other.cx) ** 2 + (candidate.cy - other.cy) ** 2 < self.merge_distance ** 2
                       for other in candidates):
                candidates.append(candidate)
        candidates.sort(key=lambda c: ((c.cx - self.center[0]) ** 2 + (c.cy - self.center[1]) ** 2, -c.score))
        return tuple(candidates[:self.maximum])

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def update(self, frame: StampedFrame) -> MapIconsResult | None:
        candidates = self._cadenced.update(frame)
        if candidates is None:
            return None
        frame_id = self.last_inference_frame_id
        assert frame_id is not None
        return MapIconsResult(candidates, frame_id)

    def with_card(self, result: MapIconsResult, card_rect: Roi | None) -> MapIconsResult:
        if card_rect is None:
            return result
        rect = RewardDialogDetector._roi(card_rect, "card_rect")
        return replace(result, candidates=tuple(
            replace(candidate, occluded=candidate.occluded or self._inside(candidate.cx, candidate.cy, rect))
            for candidate in result.candidates
        ))
