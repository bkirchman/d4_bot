from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import cv2
import numpy as np

from framework.interfaces import StampedFrame
from .map_hover import MapHoverDetector, MapHoverResult
from .reward_dialog import RewardDialogDetector, Roi
from .screen_mode import CadencedScreenModeDetector


class ScaleMeasurement(NamedTuple):
    ratio: float
    inliers: int
    valid: bool
    # SIFT/RANSAC initialization, before flow refinement; 0 inliers when unavailable.
    stage1_ratio: float
    stage1_inliers: int


def measure_scale(
    before_gray: np.ndarray, after_gray: np.ndarray, mask: np.ndarray,
) -> tuple[float, int, bool]:
    """Measure a settled zoom with scale-invariant initialization and flow refinement."""
    return measure_scale_stages(before_gray, after_gray, mask)[:3]


def measure_scale_stages(
    before_gray: np.ndarray, after_gray: np.ndarray, mask: np.ndarray,
) -> ScaleMeasurement:
    """measure_scale plus the stage-1 (SIFT/RANSAC) estimate that seeds the refinement."""
    if (before_gray.ndim != 2 or before_gray.dtype != np.uint8
            or after_gray.shape != before_gray.shape or after_gray.dtype != np.uint8
            or mask.shape != before_gray.shape or mask.dtype != np.uint8):
        raise ValueError("scale measurement requires matching uint8 grayscale images and mask")
    sift = cv2.SIFT_create(nfeatures=2500)
    keypoints_a, descriptors_a = sift.detectAndCompute(before_gray, mask)
    keypoints_b, descriptors_b = sift.detectAndCompute(after_gray, mask)
    if descriptors_a is None or descriptors_b is None:
        return ScaleMeasurement(1.0, 0, False, 1.0, 0)
    matches = [
        pair[0] for pair in cv2.BFMatcher().knnMatch(descriptors_a, descriptors_b, k=2)
        if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
    ]
    if len(matches) < 20:
        return ScaleMeasurement(1.0, len(matches), False, 1.0, 0)
    source = np.float32([keypoints_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    destination = np.float32([keypoints_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    transform, consensus = cv2.estimateAffinePartial2D(
        source, destination, method=cv2.RANSAC, ransacReprojThreshold=2,
    )
    if transform is None or consensus is None:
        return ScaleMeasurement(1.0, 0, False, 1.0, 0)
    count = int(np.count_nonzero(consensus))
    ratio = math.hypot(float(transform[0, 0]), float(transform[1, 0]))
    stage1 = (ratio, count) if math.isfinite(ratio) else (1.0, 0)
    if count < 20 or count < len(matches) * 0.5 or not math.isfinite(ratio):
        return ScaleMeasurement(ratio, count, False, *stage1)
    # Align scale first: ordinary LK patches cannot match a settled 1.5x zoom.
    size = (after_gray.shape[1], after_gray.shape[0])
    aligned = cv2.warpAffine(before_gray, transform, size)
    source = cv2.transform(source[consensus.ravel().astype(bool)], transform)
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        aligned, after_gray, source, source.copy(), winSize=(15, 15), maxLevel=2,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    if tracked is None or status is None:
        return ScaleMeasurement(ratio, count, False, *stage1)
    good = status.ravel().astype(bool)
    if np.count_nonzero(good) < 20:
        return ScaleMeasurement(ratio, int(np.count_nonzero(good)), False, *stage1)
    residual, consensus = cv2.estimateAffinePartial2D(
        source[good], tracked[good], method=cv2.RANSAC, ransacReprojThreshold=2,
    )
    if residual is None or consensus is None:
        return ScaleMeasurement(ratio, 0, False, *stage1)
    count = int(np.count_nonzero(consensus))
    ratio *= math.hypot(float(residual[0, 0]), float(residual[1, 0]))
    valid = math.isfinite(ratio) and count >= 20 and count >= np.count_nonzero(good) * 0.5
    return ScaleMeasurement(ratio, count, bool(valid), *stage1)


@dataclass(frozen=True, slots=True)
class MapPanResult:
    """Motion from the preceding sampled frame; integrate each result only once."""

    dx: float
    dy: float
    response: float
    frame_id: int
    valid: bool
    span_frames: int


class MapPanDetector:
    """Sample on frame_id multiples of cadence; skipped frames produce no result.

    Card, zoom and screen transitions wholly between samples cannot be observed.
    """

    DOWNSCALE = 2

    def __init__(
        self, config: dict[str, Any], rois: dict[str, Roi],
        screen: CadencedScreenModeDetector, hover: MapHoverDetector,
    ) -> None:
        self.cadence = RewardDialogDetector._integer(config, "cadence", 1)
        def roi(name: str) -> Roi:
            key = config.get(name)
            if not isinstance(key, str) or key not in rois:
                raise ValueError(f"{name} must reference a known ROI")
            return RewardDialogDetector._roi(rois[key], key)
        self.roi = roi("roi")
        self.reticle = roi("reticle_roi")
        names = config.get("hud_rois")
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or n not in rois for n in names):
            raise ValueError("hud_rois must reference known ROIs")
        self.hud = tuple(RewardDialogDetector._roi(rois[name], name) for name in names)
        self.min_response = RewardDialogDetector._fraction(config, "min_response")
        disagreement = config.get("zoom_disagreement_px")
        if (isinstance(disagreement, bool) or not isinstance(disagreement, (int, float))
                or not math.isfinite(disagreement) or disagreement <= 0):
            raise ValueError("zoom_disagreement_px must be a positive finite number")
        self.zoom_disagreement = float(disagreement)
        scale = config.get("zoom_scale_min")
        if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(scale) or not 0 < scale < 1):
            raise ValueError("zoom_scale_min must be a finite fraction between 0 and 1")
        self.zoom_scale_min = float(scale)
        self.zoom_guard_frames = RewardDialogDetector._integer(config, "zoom_guard_frames", 0)
        self.screen = screen
        self.hover = hover
        self._previous: np.ndarray | None = None
        self._previous_hover: MapHoverResult | None = None
        self._previous_id: int | None = None
        self._last_input_id: int | None = None
        self._input_gap = False
        self._previous_map = False
        self._disappeared_rect: Roi | None = None
        self._zoom_until_frame_id: int | None = None
        self.last_inference_frame_id: int | None = None
        _, _, width, height = self.roi
        if width < 32 or height < 32:
            raise ValueError("map pan ROI must be at least 32 pixels in each dimension")
        if width % self.DOWNSCALE or height % self.DOWNSCALE:
            raise ValueError("map pan ROI dimensions must be divisible by the downscale factor")
        self._sample_size = (width // self.DOWNSCALE, height // self.DOWNSCALE)
        self._window = cv2.createHanningWindow(self._sample_size, cv2.CV_32F)

    def _mask(self, rectangles: tuple[Roi, ...]) -> np.ndarray:
        x, y, width, height = self.roi
        mask = np.ones((height, width), dtype=np.uint8)
        for rx, ry, rw, rh in rectangles:
            left, top = max(0, rx - x), max(0, ry - y)
            right, bottom = min(width, rx + rw - x), min(height, ry + rh - y)
            if right > left and bottom > top:
                mask[top:bottom, left:right] = 0
        reduced = cv2.resize(mask.astype(np.float32), self._sample_size, interpolation=cv2.INTER_AREA)
        return (reduced == 1).astype(np.uint8)

    def _correlate(
        self, before: np.ndarray, after: np.ndarray, mask: np.ndarray,
    ) -> tuple[float, float, float, bool, bool]:
        dx, dy, response, valid, zoom = self._correlate_sample(before, after, mask)
        return dx * self.DOWNSCALE, dy * self.DOWNSCALE, response, valid, zoom

    def _correlate_sample(
        self, before: np.ndarray, after: np.ndarray, mask: np.ndarray,
    ) -> tuple[float, float, float, bool, bool]:
        if np.count_nonzero(mask) < mask.size // 4:
            return 0.0, 0.0, 0.0, False, False
        def prepare(image: np.ndarray) -> np.ndarray:
            return (image.astype(np.float32) - cv2.mean(image, mask=mask)[0]) * mask
        a, b = prepare(before), prepare(after)
        (dx, dy), response = cv2.phaseCorrelate(a * self._window, b * self._window)
        if not all(math.isfinite(v) for v in (dx, dy, response)):
            return 0.0, 0.0, 0.0, False, False
        shifts: list[tuple[float, float]] = []
        height, width = mask.shape
        for y in (0, height // 2):
            for x in (0, width // 2):
                aa = a[y:y + height // 2, x:x + width // 2]
                bb = b[y:y + height // 2, x:x + width // 2]
                window = cv2.createHanningWindow((aa.shape[1], aa.shape[0]), cv2.CV_32F)
                (sx, sy), score = cv2.phaseCorrelate(aa * window, bb * window)
                if score >= self.min_response and all(math.isfinite(v) for v in (sx, sy, score)):
                    shifts.append((sx, sy))
        differences = [
            math.hypot(sx - tx, sy - ty)
            for i, (sx, sy) in enumerate(shifts) for tx, ty in shifts[i + 1:]
        ]
        zoom = bool(differences) and float(np.median(differences)) * self.DOWNSCALE > self.zoom_disagreement
        if response < self.min_response or zoom:
            return float(dx), float(dy), float(response), False, zoom
        points = cv2.goodFeaturesToTrack(before, 200, 0.01, 8, mask=mask)
        if points is None or len(points) < 20:
            return float(dx), float(dy), float(response), False, False
        initial = points + np.array([[[dx, dy]]], dtype=np.float32)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(
            before, after, points, initial, winSize=(25, 25), maxLevel=3,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        if tracked is None or status is None:
            return float(dx), float(dy), float(response), False, False
        good = status.ravel().astype(bool)
        if np.count_nonzero(good) < 20:
            return float(dx), float(dy), float(response), False, False
        transform, inliers = cv2.estimateAffinePartial2D(
            points[good], tracked[good], method=cv2.RANSAC, ransacReprojThreshold=1.5,
        )
        if transform is None or inliers is None or np.count_nonzero(inliers) < 20:
            return float(dx), float(dy), float(response), False, False
        scale = math.hypot(float(transform[0, 0]), float(transform[1, 0]))
        zoom = abs(scale - 1) >= self.zoom_scale_min
        return float(dx), float(dy), float(response), not zoom, zoom

    def update(self, frame: StampedFrame) -> MapPanResult | None:
        if self._last_input_id is not None:
            if frame.frame_id <= self._last_input_id:
                raise ValueError("map pan frame IDs must increase")
            if frame.frame_id != self._last_input_id + 1:
                self._input_gap = True
        self._last_input_id = frame.frame_id
        if frame.frame_id % self.cadence:
            return None
        image = frame.frame
        x, y, width, height = self.roi
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("map pan frame must be a BGR image")
        if x + width > image.shape[1] or y + height > image.shape[0]:
            raise ValueError("map pan ROI must fit in frame")
        span_frames = frame.frame_id - self._previous_id if self._previous_id is not None else 0
        mode = self.screen.update(frame)
        is_map = mode is not None and mode.mode == "MAP" and self.screen.last_inference_frame_id == frame.frame_id
        hover = self.hover.update(frame) if is_map else None
        if hover is not None and hover.frame_id != frame.frame_id:
            raise ValueError("map pan requires a per-frame map hover detector")
        region = cv2.resize(image[y:y + height, x:x + width], self._sample_size, interpolation=cv2.INTER_AREA)
        crop = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        dx = dy = response = 0.0
        valid = False
        if (is_map and self._previous_map and hover is not None and self._previous_hover is not None
                and self._previous is not None and span_frames == self.cadence and not self._input_gap
                and not hover.ambiguous and not self._previous_hover.ambiguous):
            previous_rect = self._previous_hover.card_rect
            current_rect = hover.card_rect
            if (previous_rect is None) == (current_rect is None):
                rectangles = self.hud + (self.reticle,) + tuple(
                    rect for rect in (previous_rect, current_rect, self._disappeared_rect) if rect is not None
                )
                dx, dy, response, valid, zoom = self._correlate(self._previous, crop, self._mask(rectangles))
                if zoom:
                    self._zoom_until_frame_id = frame.frame_id + self.zoom_guard_frames
            self._disappeared_rect = previous_rect if previous_rect is not None and current_rect is None else None
        else:
            self._disappeared_rect = None
        if not is_map:
            self._zoom_until_frame_id = None
        elif self._zoom_until_frame_id is not None and frame.frame_id <= self._zoom_until_frame_id:
            valid = False
        self._previous, self._previous_hover = crop, hover
        self._previous_map, self._previous_id = is_map, frame.frame_id
        self._input_gap = False
        self.last_inference_frame_id = frame.frame_id
        return MapPanResult(dx, dy, response, frame.frame_id, valid, span_frames)
